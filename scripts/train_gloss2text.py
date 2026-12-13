"""Fine-tune T5 to translate ASL gloss sequences into English sentences.

Uses ASLG-PC12 (~87k gloss/English pairs) from the Hugging Face Hub.

    pip install transformers datasets sacrebleu sentencepiece accelerate
    python scripts/train_gloss2text.py --model t5-small --out runs/gloss2text --epochs 3

Then run the live demo with:  --gloss-backend t5 --gloss-model runs/gloss2text
"""
import argparse

import numpy as np

PREFIX = "translate gloss to english: "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="t5-small")
    ap.add_argument("--dataset", default="achrafothman/aslg_pc12")
    ap.add_argument("--out", default="runs/gloss2text")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max-train", type=int, default=0, help="subsample for quick runs")
    a = ap.parse_args()

    import sacrebleu
    from datasets import load_dataset
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments)

    ds = load_dataset(a.dataset)["train"]
    cols = ds.column_names
    gcol = "gloss" if "gloss" in cols else cols[0]
    tcol = "text" if "text" in cols else cols[1]
    ds = ds.filter(lambda r: r[gcol] and r[tcol])
    ds = ds.train_test_split(test_size=0.02, seed=0)
    if a.max_train:
        ds["train"] = ds["train"].select(range(min(a.max_train, len(ds["train"]))))

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model)

    def prep(batch):
        enc = tok([PREFIX + g.strip() for g in batch[gcol]], max_length=64, truncation=True)
        enc["labels"] = tok(text_target=[t.strip() for t in batch[tcol]], max_length=64,
                            truncation=True)["input_ids"]
        return enc

    tokd = ds.map(prep, batched=True, remove_columns=cols)

    def metrics(eval_pred):
        preds, labels = eval_pred
        preds = np.where(preds < 0, tok.pad_token_id, preds)
        labels = np.where(labels < 0, tok.pad_token_id, labels)
        hyp = tok.batch_decode(preds, skip_special_tokens=True)
        ref = tok.batch_decode(labels, skip_special_tokens=True)
        return {"bleu": sacrebleu.corpus_bleu(hyp, [ref]).score}

    args = Seq2SeqTrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="bleu",
        predict_with_generate=True, generation_max_length=64, logging_steps=100,
        report_to="none",
    )
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=tokd["train"],
                             eval_dataset=tokd["test"], processing_class=tok,
                             data_collator=DataCollatorForSeq2Seq(tok, model=model),
                             compute_metrics=metrics)
    trainer.train()
    print(trainer.evaluate())
    trainer.save_model(a.out)
    tok.save_pretrained(a.out)


if __name__ == "__main__":
    main()
