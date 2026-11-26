"""
Date: 2021-06-01 17:18:25
LastEditors: GodK
"""
import time

common = {
    "exp_name": "ich_ner",
    "encoder": "BERT",
    "data_home": "./datasets",
    "bert_path": "../../model_hub/chinese-bert-wwm-ext",
    "run_type": "train",
    "f1_2_save": 0.0,
    "logger": "default"
}

wandb_config = {
    "run_name": time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()),
    "log_interval": 10
}

train_config = {
    "train_data": "train_gp.jsonl",      # 改成 _gp
    "valid_data": "dev_gp.jsonl",        # 改成 _gp
    "test_data": "test_gp.jsonl",
    "ent2id": "ent2id.json",
    "path_to_save_model": "./outputs",
    "hyper_parameters": {
        "lr": 2e-5,
        "batch_size": 16,
        "epochs": 15,
        "seed": 2333,
        "max_seq_len": 512,
        "scheduler": "CAWR"
    }
}

eval_config = {
    "model_state_dir": "./outputs/ich_ner/",
    "run_id": "",
    "last_k_model": 1,
    "predict_data": "test_gp.jsonl",
    "ent2id": "ent2id.json",
    "save_res_dir": "./results",
    "hyper_parameters": {
        "batch_size": 4,
        "max_seq_len": 512,
    }
}

cawr_scheduler = {
    "T_mult": 1,
    "rewarm_epoch_num": 2,
}
step_scheduler = {
    "decay_rate": 0.999,
    "decay_steps": 200,
}

train_config["hyper_parameters"].update(**cawr_scheduler, **step_scheduler)
train_config = {**train_config, **common, **wandb_config}
eval_config = {**eval_config, **common}
