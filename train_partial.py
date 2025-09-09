import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch

from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq
from transformers.training_args import TrainingArguments
from transformers.trainer import Trainer
import wandb


load_dotenv()



BOS_TOKEN = 1
SOH = 64400
EOH = 64401
SOT = 64402
EOT = 64403
SOM = 64404
EOM = 64405
SOS = 64406
EOS = 64407
AUDIO_TOKEN_OFFSET = 64408


def tokenize_audio(
    audio: list[int],
    starting_offset: int = AUDIO_TOKEN_OFFSET,
    codebook_size: int = 2048,
    codebooks: int = 8,
) -> list[int]:
    codes = []

    tensor = torch.tensor(audio, dtype=torch.int64)
    tensor = tensor.view(1, -1)
    tensor = tensor.view(1, 8, -1)

    assert len(audio) % codebooks == 0, "Audio must be a multiple of codebooks in length."
    assert isinstance(audio, list), "Audio must be a list of integers."

    for time in range(tensor.shape[2]):
        for codebook in range(tensor.shape[1]):
            token_id = tensor[0, codebook, time].item()
            offset = starting_offset + (codebook * codebook_size)
            codes.append(token_id + offset)

    # Assert at all codes are within the expected range
    return codes


def process_sample(
    tokenizer,
    sample: dict,
) -> dict:
    if 'codes' in sample:
        audio_codes = sample['codes']
    else:
        audio_codes: list[int] = sample['input_ids']

    text = sample['text']
    ret = {}

    # Tokenize the audio codes
    try:
        codes = tokenize_audio(audio_codes)
    except Exception as e:
        print(f"Error processing sample: {e}")
        return {}

    text_ids = tokenizer(text, add_special_tokens=False)
    text_ids = text_ids['input_ids']
    input_ids = (
        [BOS_TOKEN, SOH, SOT] +
        text_ids +
        [EOT, EOH, SOM, SOS] +
        codes +
        [EOS, EOM]
    )

    ret["input_ids"] = input_ids
    ret["labels"] = input_ids  # For training, labels are the same as input

    # Create attention mask: only audio codes and ending two codes (EOS, EOM) get attention
    attention_mask = [0] * len(input_ids)

    # Calculate positions
    beginning_tokens_len = 3  # BOS_TOKEN, SOH, SOT
    text_len = len(text_ids)
    middle_tokens_len = 4  # EOT, EOH, SOM, SOS
    audio_codes_len = len(codes)
    ending_tokens_len = 2  # EOS, EOM

    # Set attention mask to 1 for audio codes
    audio_start_idx = beginning_tokens_len + text_len + middle_tokens_len
    audio_end_idx = audio_start_idx + audio_codes_len
    for i in range(audio_start_idx, audio_end_idx):
        attention_mask[i] = 1

    # Set attention mask to 1 for ending two codes (EOS, EOM)
    ending_start_idx = audio_end_idx
    for i in range(ending_start_idx, ending_start_idx + ending_tokens_len):
        attention_mask[i] = 1

    ret["attention_mask"] = attention_mask
    ret['length'] = len(codes)
    return ret



def main(
    warmup_ratio: float = 0.01,
    lr_scheduler: str = "cosine",
    output_directory: Path = Path("runs-v4"),
) -> None:
    batch_size: int = 32
    gradient_accumulation_steps: int = 2
    epochs: int = 1
    learning_rate: float = 1e-4
    max_token_length: int = 2048

    model_path = "jspaulsen/mimi-lfm2-pt"
    # model_path: Path = Path("qa-runs/zany-snowball-20/checkpoint-3338")  # text-qa
    # model_path: Path = Path("runs-v4/driven-glade-2/checkpoint-124988")

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        attn_implementation="flash_attention_2",
        device_map="auto",
        torch_dtype=torch.bfloat16,
        use_cache=False,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_path)


    def _process_sample(sample):
        return process_sample(tokenizer, sample)

    dataset = load_dataset("jspaulsen/emilia-yodas-en-mimi", split="train")

    # Filter out anything with a length > 2048 tokens
    # and any samples with a DNS MOS score < 3.2
    dataset = dataset.filter(lambda x: x['length'] <= max_token_length and x['dnsmos'] >= 3.2, num_proc=10)

    # Shuffle and take 1 million rows
    dataset = dataset.shuffle(seed=2202)
    dataset = dataset.select(range(1_000_000))


    dataset = dataset.map(
        _process_sample,
        remove_columns=[name for name in dataset.column_names if name not in ['input_ids', 'attention_mask', 'labels', 'length']],
        num_proc=10,
    )

    # Filter out anything with a length > 2048 tokens
    split = dataset.train_test_split(test_size=0.001)

    dataset = split["train"]
    eval_dataset = split["test"]

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer)


    wandb.init(
        project="mimi-lfm2-v5",
        config={
            "learning_rate": learning_rate,
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum_steps": gradient_accumulation_steps,
            "warmup_ratio": warmup_ratio,
            "lr_scheduler_type": lr_scheduler,
        }
    )

    if not wandb.run or not wandb.run.name:
        raise ValueError("WandB run name is not set. Please set it before running the script.")

    name = wandb.run.name
    output_directory = output_directory / name
    output_directory.mkdir(parents=True, exist_ok=True)

    torch.cuda.empty_cache()
    torch.cuda.synchronize()


    trainer = Trainer(
        model=model,
        train_dataset=dataset,  # type: ignore
        eval_dataset=eval_dataset,  # type: ignore
        data_collator=data_collator,
        args=TrainingArguments(
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            gradient_checkpointing=True,
            num_train_epochs=epochs,
            learning_rate=learning_rate,
            warmup_ratio=warmup_ratio,
            # warmup_steps=500,

            metric_for_best_model="loss",
            eval_strategy="steps",
            eval_steps=100,

            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            logging_steps=1,
            save_steps=1000,
            save_total_limit=10,

            # https://huggingface.co/docs/bitsandbytes/v0.43.0/en/optimizers#paged-optimizers
            optim="paged_adamw_8bit",
            # optim="adamw_8bit"
            weight_decay=0.01, # Turn this on if overfitting
            lr_scheduler_type=lr_scheduler,
            max_grad_norm=10,
            seed=2202,
            output_dir=str(output_directory),
            report_to="wandb",
        ),
    )

    trainer.train()
    # trainer.train(resume_from_checkpoint="runs-v4/feasible-river-10/checkpoint-37000")


if __name__ == "__main__":
    main()
