# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# import torch

# import wandb
# from dotenv import load_dotenv

# from transformers import (
#     AutoModelForCausalLM,
#     AutoTokenizer,
#     BitsAndBytesConfig,
#     TrainingArguments,
#     Trainer,
#     DataCollatorForSeq2Seq
# )

# from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
# from datasets import load_dataset, concatenate_datasets, disable_caching

# from transform import transform_dataset


# load_dotenv()


# def main(
#     r: int = 32,
#     lora_alpha_multiplier: int = 2,
#     warmup_ratio: float = 0.05,
#     lr: float = 2e-4,
#     epochs: int = 1,
#     batch_size: int = 4,
#     grad_accum_steps: int = 8,
#     lr_sched_type: str = "linear",
# ) -> None:
#     model_name = "canopylabs/orpheus-3b-0.1-ft"
#     lora_alpha = r * lora_alpha_multiplier

#     name = f"orpheus-qlora-glimpsed-r{r}-la{lora_alpha}-lr{lr}-b{batch_size}-g{grad_accum_steps}-wu{warmup_ratio}-e{epochs}-{lr_sched_type}"

#     wandb.init(
#         project="orpheus-qlora-glimpsed",
#         name=name,
#         config={
#             "r": r,
#             "lora_alpha": lora_alpha,
#             "learning_rate": lr,
#             "epochs": epochs,
#             "batch_size": batch_size,
#             "grad_accum_steps": grad_accum_steps,
#             "warmup_ratio": warmup_ratio,
#             "lr_scheduler_type": lr_sched_type,
#         }
#     )

#     bnb_config = BitsAndBytesConfig(
#         load_in_4bit=True,
#         bnb_4bit_quant_type="nf4",  # Use "nf4" for 4-bit NormalFloat
#         bnb_4bit_compute_dtype=torch.bfloat16, # Use bfloat16 for faster computation
#         bnb_4bit_use_double_quant=True, # Optional, for slightly better quality
#     )

#     # 2. Load the base model with the quantization config
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name,
#         quantization_config=bnb_config,
#         device_map="auto",  # Automatically maps the model to the available GPU
#         torch_dtype=torch.bfloat16, # Match the compute dtype
#     )

#     # 3. Load the tokenizer
#     tokenizer = AutoTokenizer.from_pretrained(model_name)

#     if tokenizer.pad_token is None:
#         tokenizer.pad_token = tokenizer.eos_token

#     # Set padding side to right to prevent issues with generation
#     tokenizer.padding_side = "right"


#     # --- PEFT/LoRA Configuration ---

#     # 1. Prepare the model for k-bit training
#     # This enables gradient checkpointing and prepares the model for LoRA.
#     model = prepare_model_for_kbit_training(model)

#     # 2. Define the LoraConfig
#     lora_config = LoraConfig(
#         r=r,
#         lora_alpha=lora_alpha,
#         target_modules=["q_proj", "k_proj", "v_proj", "o_proj","gate_proj", "up_proj", "down_proj"],
#         lora_dropout=0.01,  # Dropout rate for LoRA layers
#         bias="none",
#         task_type="CAUSAL_LM", # Specify the task type
#     )

#     # 3. Apply the PEFT model wrapper
#     model = get_peft_model(model, lora_config)

#     # Optional: Print trainable parameters to verify LoRA setup
#     model.print_trainable_parameters()
#     disable_caching()


#     # --- Dataset Loading & Preparation (Largely unchanged) ---
#     glimpsed = load_dataset(
#         "audiofolder",
#         data_dir="../dataset-redux/dataset/glimpsed/normalized",
#         split="train",
#     )

#     defiant = load_dataset(
#         "audiofolder",
#         data_dir="../dataset-redux/dataset/defiant/normalized",
#         split="train",
#     )
#     valk = load_dataset(
#         "audiofolder",
#         data_dir="../dataset-redux/dataset/valk/normalized",
#         split="train",
#     )

#     dataset = concatenate_datasets([glimpsed, defiant, valk])
#     # dataset = glimpsed

#     dataset = dataset.filter(lambda x: len(x["audio"]["array"]) / x["audio"]["sampling_rate"] >= 1.2)
#     # dataset = dataset.filter(lambda x: len(x["audio"]["array"]) / x["audio"]["sampling_rate"] <= 30.0)

#     # filter out nisqa_mos	nisqa_noisiness	nisqa_discontinuity	nisqa_coloration if < 3.5
#     # file_name,text,length_ms,p808_mos,mos_sig,mos_bak,mos_ovr,nisqa_mos,nisqa_noisiness,nisqa_discontinuity,nisqa_coloration,nisqa_loudness,ce,cu,pc,pq,sr_score,sr_prediction
#     dataset = dataset.filter(lambda x: x["nisqa_mos"] is not None and x["nisqa_mos"] >= 3.5)
#     dataset = dataset.filter(lambda x: x["nisqa_noisiness"] is not None and x["nisqa_noisiness"] >= 3.8)
#     dataset = dataset.filter(lambda x: x["nisqa_discontinuity"] is not None and x["nisqa_discontinuity"] >= 3.5)
#     dataset = dataset.filter(lambda x: x["nisqa_coloration"] is not None and x["nisqa_coloration"] >= 3.0)

#     # filter out any samples that have a sr_prediction of "False"
#     dataset = dataset.filter(lambda x: x["sr_prediction"] == True)

#     # Your transformation function remains the same
#     dataset = transform_dataset(tokenizer=tokenizer, dataset=dataset)
#     data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model) # model arg is optional but good practice

#     # --- Trainer Setup ---
#     # We use the standard Hugging Face Trainer
#     print(f"######################## Dataset size: {len(dataset)} ########################")

#     # Check for bfloat16 support
#     is_bf16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

#     trainer = Trainer(
#         model=model,
#         train_dataset=dataset,
#         data_collator=data_collator,
#         args=TrainingArguments(
#             per_device_train_batch_size=batch_size,
#             gradient_accumulation_steps=grad_accum_steps,
#             warmup_ratio=warmup_ratio,
#             num_train_epochs=epochs,
#             learning_rate=lr,
#             fp16=(not is_bf16_supported), # Use fp16 if bf16 is not supported
#             bf16=is_bf16_supported,     # Use bf16 if supported
#             logging_steps=1,
#             save_steps=100,
#             optim="paged_adamw_8bit", # Use paged optimizer for QLoRA
#             weight_decay=0.01,
#             lr_scheduler_type=lr_sched_type,
#             seed=3407,
#             output_dir=name,
#             report_to="wandb",
#             # Enable gradient checkpointing in TrainingArguments
#             gradient_checkpointing=True,
#             label_names=["labels"],
#         ),
#     )

#     trainer_stats = trainer.train()

# if __name__ == "__main__":
#     main()
