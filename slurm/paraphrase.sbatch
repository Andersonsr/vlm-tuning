#!/bin/bash
# Paraphrases of the geo training captions with Qwen3-32B (paraphraseCaptions.py, vLLM), single GPU. Submit from the
# vlm-tuning root:
#   sbatch slurm/paraphrase.sbatch
#   sbatch slurm/paraphrase.sbatch --limit 20 --fields 1          # quick test: 20 composition captions
# Qwen/Qwen3-32B is read from the HuggingFace cache (HF_HOME), offline. ANNOTATION (default the v4 train csv) gives
# the captions, OUTPUT (default $PROJECT_HOME/data/Dataset/v4/paraphrases.json) the result, used in training with
# --paraphrases <OUTPUT>. Extra arguments go to paraphraseCaptions.py. Runs in the vllm env.
#SBATCH --job-name=paraphrase
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1                 # Qwen3-32B in bf16 (~65 GB): one 80 GB gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --account=tornado
#SBATCH --output=logs/%x-%j.out
##SBATCH --partition=tc

set -eo pipefail
. ~/.bashrc
conda activate vllm  # vllm, pandas, omegaconf, pillow (vllm pins its own torch, kept apart from cap)
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1  # the weights are in the HF cache
set -u

PROJECT_HOME=${PROJECT_HOME:?set PROJECT_HOME in the cap env}
ANNOTATION=${ANNOTATION:-$PROJECT_HOME/data/Dataset/v4/train.csv}
OUTPUT=${OUTPUT:-$PROJECT_HOME/data/Dataset/v4/paraphrases.json}

mkdir -p logs
echo "$(date) job $SLURM_JOB_ID annotation=$ANNOTATION output=$OUTPUT"

python paraphraseCaptions.py --annotation "$ANNOTATION" --output "$OUTPUT" "$@"
