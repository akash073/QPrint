#!/usr/bin/env python3
"""Phi-4-mini-instruct 4-bit QLoRA binary CLASSIFIER for 10 numeric telemetry features.

Train: CSVs recursively under ./train, including nested device folders.
Test:  CSVs recursively under ./test, NEVER used for scaling, model or threshold selection.
Uses a sequence-classification head (not next-token text generation).

Jupyter: Edit configuration below, then execute this entire cell.
Runs prepare-only audits when PREPARE_ONLY=True.

Uses microsoft/Phi-4-mini-instruct via Hugging Face.
Requires recent transformers, peft, accelerate, bitsandbytes, torch, scikit-learn,
pandas, numpy and a compatible NVIDIA CUDA GPU for training.
"""
from __future__ import annotations
from types import SimpleNamespace
import json
import random
import inspect
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

FEATURES = [
    "execution_time_sec",
    "cpu_usage_pct",
    "cpu_clock_mhz",
    "ram_usage_pct",
    "memory_footprint_mb",
    "cpu_energy_kwh",
    "ram_energy_kwh",
    "total_energy_kwh",
    "cpu_temp_c",
    "cpu_cores_used",
]
META_KEYS = ['dataset_name', 'model_type', 'sample_index']
assert len(FEATURES) == 10 and 'quantum_computing' not in FEATURES, 'Target label must not be an input feature'


def normalize_target(v):
    s = str(v).strip().lower()
    if s in ('true', '1', '1.0'): return 1
    if s in ('false', '0', '0.0'): return 0
    raise ValueError(f'Unexpected quantum_computing label {v!r}')


def read_folder(root, name):
    root = Path(root)
    if not root.is_dir(): raise FileNotFoundError(f'Missing folder: {root}')
    paths = sorted(p for p in root.rglob('*.csv') if p.is_file())
    if not paths: raise FileNotFoundError(f'No CSVs in {root}')
    frames = []
    for p in paths:
        header = set(pd.read_csv(p, nrows=0).columns)
        required = set(FEATURES) | {'quantum_computing'}
        if not required <= header:
            if 'quantum_computing' not in header and not set(FEATURES) & header:
                print(f'[{name}] Skip unrelated CSV: {p}')
                continue
            raise ValueError(f'{p}: missing columns {sorted(required-header)}')
        df = pd.read_csv(p, low_memory=False)
        if df.empty: continue
        if df.quantum_computing.isna().any(): raise ValueError(f'{p}: missing labels')
        df = df.copy()
        df['target'] = df.quantum_computing.map(normalize_target).astype(int)
        for c in FEATURES: df[c] = pd.to_numeric(df[c], errors='coerce')
        df['source_file'] = str(p.resolve())
        df['device_folder'] = str(p.relative_to(root).parts[0]) if len(p.relative_to(root).parts)>1 else 'root'
        df['dataset_name'] = (df['dataset'].fillna('unknown').astype(str).str.strip()
                              if 'dataset' in df else 'unknown')
        if 'model_type' not in df: df['model_type'] = 'unknown'
        if 'sample_index' not in df: df['sample_index'] = np.nan
        frames.append(df)
        print(f'[{name}] {p}: {len(df)} rows')
    if not frames: raise ValueError(f'No usable telemetry in {root}')
    df = pd.concat(frames, ignore_index=True, sort=False)
    before = len(df)
    # Avoid loading both combined and constituent per-model records twice.
    df = df.drop_duplicates(subset=[c for c in df if c not in ('source_file', 'device_folder')]).reset_index(drop=True)
    print(f'[{name}] {len(df)} rows; removed {before-len(df)} duplicate full records')
    return df


def audit(train, test, strict_image_disjoint=False):
    if set(train.target) != {0, 1}: raise ValueError('Training must include both classes')
    signatures = FEATURES + ['target']
    t1 = set(pd.util.hash_pandas_object(train[signatures], index=False).tolist())
    t2 = set(pd.util.hash_pandas_object(test[signatures], index=False).tolist())
    if t1 & t2:
        raise ValueError(f'{len(t1&t2)} identical feature+label signatures appear in both folders')
    def groups(df):
        v = df.dropna(subset=['sample_index'])
        return set(zip(v.dataset_name, v.model_type, v.sample_index))
    n_overlap = len(groups(train) & groups(test))
    if n_overlap and strict_image_disjoint:
        raise ValueError(f'{n_overlap} overlapping dataset/model/image identities')
    if n_overlap:
        print(f'[WARNING] {n_overlap} dataset/model/image IDs recur across folders. '
              'This is a held-out-device, NOT image-disjoint evaluation.')
    devices_train=set(train.device_folder); devices_test=set(test.device_folder)
    if devices_train & devices_test:
        print('[WARNING] Device folder names overlap across train and test:', devices_train & devices_test)
    print('TRAIN label counts:', train.target.value_counts().sort_index().to_dict())
    print('TEST label counts:', test.target.value_counts().sort_index().to_dict())


def split_train_validation(train, seed, fraction):
    """Make train-only validation groups so repeated image measurements stay together.
    Group identifiers omit device, preventing the same dataset/model/sample ID from
    appearing in both training and validation even when collected on two devices.
    """
    if not (0 < fraction < 0.5): raise ValueError('--val-fraction must be between 0 and 0.5')
    df = train.copy()
    df['_grp'] = [f'{r.dataset_name}|{r.model_type}|{r.sample_index}'
                  if pd.notna(r.sample_index) else f'row:{i}'
                  for i, r in df.iterrows()]
    g = df.groupby('_grp', sort=True)['target'].agg(['nunique','first']).reset_index()
    if (g['nunique'] != 1).any(): raise ValueError('Conflicting labels in a validation group')
    if g['first'].value_counts().min() < 3:
        raise ValueError('Too few independent groups of each class to split validation')
    train_g, val_g = train_test_split(g['_grp'], test_size=fraction,
                                    stratify=g['first'], random_state=seed)
    tr = df[df['_grp'].isin(set(train_g))].drop(columns='_grp').reset_index(drop=True)
    va = df[df['_grp'].isin(set(val_g))].drop(columns='_grp').reset_index(drop=True)
    if set(tr.target) != {0,1} or set(va.target) != {0,1}:
        raise ValueError('Validation partition must contain both classes')
    return tr, va


class FeatureFormatter:
    """Train-only robust scaling. No test-data calibration or label-derived statistics."""
    def fit(self, df):
        x = df[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
        self.medians = x.median(axis=0).fillna(0.0)
        q25 = x.quantile(.25); q75=x.quantile(.75)
        scales = (q75-q25).fillna(0.0)
        # Constant or near-constant features are explicitly zeroed when observed.
        self.scales = scales.where(scales>1e-15, 1.0)
        return self

    def format(self, row):
        entries=[]
        for key in FEATURES:
            value = row[key]
            if pd.isna(value) or not np.isfinite(float(value)):
                desc='missing'
            else:
                z = (float(value)-float(self.medians[key]))/float(self.scales[key])
                z = float(np.clip(z, -100, 100))
                desc=f'{z:+.3f}'
            entries.append(f'{key}={desc}')
        # Consistent fixed syntax avoids extremely small scientific-notation strings.
        return ('Classify resource telemetry as classical inference (0) or quantum-circuit '
                'simulation (1). Each number is standardized using training-only '
                'median/IQR. Return the class.\n' + '; '.join(entries))

    def save(self, path):
        Path(path).write_text(json.dumps({
            'features':FEATURES,
            'medians':{k:float(self.medians[k]) for k in FEATURES},
            'iqr_scales':{k:float(self.scales[k]) for k in FEATURES},
        },indent=2),encoding='utf-8')


def metric_row(df, prob, threshold, name):
    y=df.target.to_numpy(dtype=int)
    pred=(np.asarray(prob)>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'dataset':name, 'n_test':len(y), 'threshold':threshold,
            'balanced_accuracy_pct':100*balanced_accuracy_score(y,pred) if len(set(y))==2 else np.nan,
            'accuracy_pct':100*accuracy_score(y,pred),
            'macro_f1_pct':100*f1_score(y,pred,average='macro',zero_division=0),
            'precision_quantum_pct':100*precision_score(y,pred,zero_division=0),
            'recall_quantum_pct':100*recall_score(y,pred,zero_division=0),
            'auroc_pct':100*roc_auc_score(y,prob) if len(set(y))==2 else np.nan,
            'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}


def select_threshold(y, scores):
    """Select balanced accuracy threshold on training-derived validation ONLY."""
    scores=np.asarray(scores, dtype=float)
    choices=np.unique(np.r_[0.5, np.linspace(0.05,0.95,91)])
    candidates=[]
    for t in choices:
        pred=(scores>=t).astype(int)
        b=balanced_accuracy_score(y,pred)
        candidates.append((float(b), -abs(float(t)-.5), float(t)))
    return max(candidates)[2]


# JUPYTER CONFIGURATION: Edit these values and run this single cell.
TRAIN_DIR = Path("./train")
TEST_DIR = Path("./test")
OUT_DIR = Path("phi4_mini_classification_results")
PREPARE_ONLY = False
STRICT_IMAGE_DISJOINT = False
SEED = 42
EPOCHS = 3.0
LEARNING_RATE = 2e-4
MAX_LENGTH = 256
VAL_FRACTION = 0.20
MODEL_ID = "microsoft/Phi-4-mini-instruct"


def main():
    args = SimpleNamespace(
        train_dir=Path(TRAIN_DIR),
        test_dir=Path(TEST_DIR),
        out_dir=Path(OUT_DIR),
        prepare_only=PREPARE_ONLY,
        strict_image_disjoint=STRICT_IMAGE_DISJOINT,
        seed=SEED,
        epochs=EPOCHS,
        lr=LEARNING_RATE,
        max_length=MAX_LENGTH,
        val_fraction=VAL_FRACTION,
        model_id=MODEL_ID,
    )
    args.out_dir.mkdir(parents=True,exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed)
    train=read_folder(args.train_dir,'TRAIN')
    test=read_folder(args.test_dir,'TEST')
    audit(train,test,strict_image_disjoint=args.strict_image_disjoint)
    tr,val=split_train_validation(train,args.seed,args.val_fraction)
    # Scaler fitted only on actual optimization split, not on validation or test.
    fmt=FeatureFormatter().fit(tr)
    fmt.save(args.out_dir/'train_feature_scaler.json')
    for name, df in [('train',tr),('validation',val),('test',test)]:
        df.to_csv(args.out_dir/f'{name}_loaded.csv',index=False)
        print(f'{name}: {len(df)} rows, labels {df.target.value_counts().to_dict()}')
    if args.prepare_only:
        print('Data validation and train-only scaling ready; NO model was loaded.')
        return

    import torch
    from transformers import (AutoTokenizer,AutoModelForSequenceClassification,
                              BitsAndBytesConfig,TrainingArguments,Trainer,
                              DataCollatorWithPadding)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if not torch.cuda.is_available():
        raise RuntimeError('4-bit QLoRA needs a compatible NVIDIA CUDA GPU')
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model_id=args.model_id
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Left padding ensures decoder-only sequence classifiers pool the final real token.
    tokenizer.padding_side = 'left'

    class TraceDataset(torch.utils.data.Dataset):
        def __init__(self,df):
            self.df=df.reset_index(drop=True)
            self.inputs=[]
            for _,r in self.df.iterrows():
                obj=tokenizer(fmt.format(r),truncation=True,max_length=args.max_length,
                              add_special_tokens=True)
                self.inputs.append({**obj,'labels':int(r.target)})
        def __len__(self):return len(self.inputs)
        def __getitem__(self,i):return self.inputs[i]

    ds_tr,ds_val,ds_test=(TraceDataset(d) for d in (tr,val,test))
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                            bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16))
    base = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=2, quantization_config=quant,
        device_map='auto', trust_remote_code=True, ignore_mismatched_sizes=True
    )
    base.config.problem_type = 'single_label_classification'
    base.config.pad_token_id = tokenizer.pad_token_id
    base.config.id2label = {0: 'classical', 1: 'quantum_simulation'}
    base.config.label2id = {'classical': 0, 'quantum_simulation': 1}
    base.config.use_cache = False
    available = {name.rsplit('.', 1)[-1] for name, _ in base.named_modules()}
    requested = {'qkv_proj', 'o_proj', 'gate_up_proj', 'down_proj'}
    missing = requested - available
    if missing:
        raise RuntimeError(f'Phi-4 LoRA modules unavailable: {sorted(missing)}; check installed Transformers and model architecture')
    if 'score' not in available:
        raise RuntimeError('Expected sequence-classification head named score; inspect model modules before training')
    base = prepare_model_for_kbit_training(base)
    peft_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=.05,
        target_modules=['qkv_proj', 'o_proj', 'gate_up_proj', 'down_proj'],
        modules_to_save=['score'], task_type='SEQ_CLS', bias='none'
    )
    model=get_peft_model(base,peft_config)
    model.config.use_cache=False
    model.print_trainable_parameters()

    def compute_metrics(p):
        logits = np.asarray(p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions)
        pred=logits.argmax(-1)
        y=np.asarray(p.label_ids)
        return {'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
                'accuracy':float(accuracy_score(y,pred))}

    kwargs=dict(output_dir=str(args.out_dir/'trainer'),per_device_train_batch_size=1,
        per_device_eval_batch_size=1,gradient_accumulation_steps=8,
        learning_rate=args.lr,num_train_epochs=args.epochs,
        lr_scheduler_type='cosine',warmup_ratio=.05,logging_steps=10,
        save_strategy='epoch',save_total_limit=2,
        load_best_model_at_end=True,metric_for_best_model='balanced_accuracy',
        greater_is_better=True,report_to='none',seed=args.seed,
        bf16=torch.cuda.is_bf16_supported(),fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,remove_unused_columns=False)
    # Adapt to the installed Transformers API, including builds without warmup_ratio.
    import math
    param_names = inspect.signature(TrainingArguments.__init__).parameters
    kwargs['eval_strategy' if 'eval_strategy' in param_names else 'evaluation_strategy'] = 'epoch'
    if 'warmup_ratio' not in param_names:
        kwargs.pop('warmup_ratio', None)
        if 'warmup_steps' in param_names:
            steps_per_epoch = math.ceil(math.ceil(len(ds_tr) / kwargs['per_device_train_batch_size']) /
                                        kwargs['gradient_accumulation_steps'])
            kwargs['warmup_steps'] = max(0, math.ceil(0.05 * steps_per_epoch * args.epochs))
            print(f'Transformers compatibility: using warmup_steps={kwargs["warmup_steps"]}')
        else:
            print('WARNING: This Transformers version supports neither warmup_ratio nor warmup_steps; warmup disabled.')
    unsupported = sorted(k for k in kwargs if k not in param_names)
    if unsupported:
        print('WARNING: Installed TrainingArguments does not support:', unsupported)
        for key in unsupported:
            kwargs.pop(key)
    eval_key = 'eval_strategy' if 'eval_strategy' in param_names else 'evaluation_strategy'
    if eval_key not in param_names or 'save_strategy' not in param_names:
        raise RuntimeError('Your Transformers TrainingArguments is too old for epoch evaluation/checkpoint selection. Upgrade transformers.')
    if 'load_best_model_at_end' not in param_names:
        raise RuntimeError('Your Transformers version cannot select the best validation checkpoint. Upgrade transformers.')
    print('Transformers TrainingArguments compatibility settings:', sorted(kwargs))
    training_args = TrainingArguments(**kwargs)
    trainer=Trainer(model=model,args=training_args,train_dataset=ds_tr,
                    eval_dataset=ds_val,compute_metrics=compute_metrics,
                    data_collator=DataCollatorWithPadding(tokenizer,padding=True))
    trainer.train()
    adapter_dir=args.out_dir/'phi4_mini_lora_adapter'
    trainer.save_model(str(adapter_dir)); tokenizer.save_pretrained(adapter_dir)
    model.eval()
    model.config.use_cache=False

    def predict_prob(ds):
        # Trainer.predict returns [n,2] classification logits, not text token scores.
        out=trainer.predict(ds)
        logits=out.predictions[0] if isinstance(out.predictions,tuple) else out.predictions
        logits=np.asarray(logits,dtype=np.float64)
        logits-=logits.max(axis=1,keepdims=True)
        p=np.exp(logits)
        p/=p.sum(axis=1,keepdims=True)
        return p[:,1]

    train_prob=predict_prob(ds_tr)
    val_prob=predict_prob(ds_val)
    threshold=select_threshold(val.target.to_numpy(),val_prob)
    print(f'Validation-selected threshold: {threshold:.2f}')
    test_prob=predict_prob(ds_test)

    diag=[]
    for name,df,p in [('TRAIN',tr,train_prob),('VALIDATION',val,val_prob)]:
        diag.extend([metric_row(df,p,0.5,name+'@0.5'),metric_row(df,p,threshold,name+'@calibrated')])
    pd.DataFrame(diag).to_csv(args.out_dir/'train_validation_diagnostics.csv',index=False)
    print(pd.DataFrame(diag).to_string(index=False))
    test_pred=(test_prob>=threshold).astype(int)
    predictions=test[['source_file','device_folder','dataset_name','model_type','sample_index','target']].copy()
    predictions=predictions.rename(columns={'dataset_name':'dataset','target':'true_label'})
    predictions['quantum_probability']=test_prob
    predictions['prediction']=test_pred
    predictions.to_csv(args.out_dir/'phi4_mini_predictions.csv',index=False)
    metrics=[metric_row(grp,test_prob[np.array(list(idx),dtype=int)],threshold,name)
             for name,idx in test.reset_index(drop=True).groupby('dataset_name').groups.items()
             for grp in [test.iloc[list(idx)]]]
    metrics.append(metric_row(test,test_prob,threshold,'ALL'))
    result=pd.DataFrame(metrics)
    result.to_csv(args.out_dir/'phi4_mini_metrics.csv',index=False)
    print('\nHELD-OUT TEST RESULTS (never used for training or selection):')
    print(result.to_string(index=False))
    (args.out_dir/'run_config.json').write_text(json.dumps({
        'model_id':model_id,'train_dir':str(args.train_dir), 'test_dir':str(args.test_dir),
        'epochs':args.epochs,'seed':args.seed,'validation_fraction':args.val_fraction,
        'selected_threshold':threshold,'model_type':'sequence_classification',
        'features':FEATURES,'training_examples':len(tr),'validation_examples':len(val),
        'test_examples':len(test)},indent=2),encoding='utf-8')
    print('Saved:',args.out_dir.resolve())

# Run immediately when the cell executes.
main()
