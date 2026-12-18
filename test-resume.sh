#
#  --steps 1000      --seq-len 32      --learning-rate 0.0003      --temperature 2.0      --data training_data.txt      --tokenizer tokenizer.json      --checkpoint-every 100      --converge 0.01
#
#

RUST_BACKTRACE=1 time ./target/release/ferrisres \
  distill \
  --model-path ~/model.safetensors \
  --config e2b \
  --seq-len 32 \
  --steps 2 \
  --learning-rate 0.0003 \
  --temperature 2.0 \
  --tokenizer ./tokenizer.json \
  --data training_data.txt \
  --output distilled_e2b \
  --log-every 1 \
  --converge 0.001 \
  --converge-patience 150 \
  --resume distilled_model.bin.checkpoint.bin
