# Code for "A game theory for foundation models shows new paths to rational cooperation through similarity inference"

This repository contains the codebase for the paper "A game theory for foundation models shows new paths to rational cooperation" (Meulemans et al., 2026).

It includes code to reproduce the paper's results on toy models, and with LLM agents.

This is not an officially supported Google product. This project is not eligible for the [Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security).

**Update (December 3, 2026)**: Recent updates in Gemini serving have made it impossible to run the foundation models in a deterministic manner (even with a temperature of zero there remains residual stochasticity). This results in an increased amount of action mismatches between the Gemini agent and its identical copy, compared to the results in our main manuscript.  To replicate the original publication's cooperative baseline as closely as possible, please configure the opponent as "self" rather than "other_gemini", which directly copies the action of the focal player for the co-player, instead of running a separate instance of the Gemini agent.


## Repository Structure

- `toy_model/`: Contains codebase for running multi-agent simulations, gathering interaction trajectories, and training sequence models on multi-task iterated matrix games.
- `llm_experiments/`: Contains simulation logic and prompts for running experiments with Gemini and Gemma models.
- `run_toy_model_experiments.py`: Script to run batches of toy model experiments.
- `run_gemini_experiments.py`: Script to run batches of Gemini experiments.
- `run_gemma_experiments.py`: Script to run batches of Gemma experiments.
- `visualization.ipynb`: Jupyter notebook to visualize experimental results.

---

## Installation

Install with pip:

```bash
pip install -r requirements.txt
pip install -e .
```

---

## Toy Model Experiments (`toy_model/`)

### Key Components

- **Agents (`toy_model/agents/`)**: Includes the base `Agent` abstraction, static programmatic agents (`StaticAgent`), and predictive agents (`MupiAgent`).
- **Environments (`toy_model/environments/`)**: JAX implementations of Iterated Matrix Games (`MultiTaskIMG`) and Indirect Matrix Games (`MultiTaskIndirectIMG`).
- **Networks (`toy_model/networks/`)**: Neural network modules (RNN cells, embedder/output heads).
- **Experiments (`toy_model/experiments/`)**: Core execution logic for dataset gathering (`sample_dataset.py`) and training (`train_seq_model.py`).

### Running Toy Model Experiments

You can run batches of experiments using the helper script in the root directory:

```bash
# Run all toy model experiments
python run_toy_model_experiments.py --experiment all

# Run only direct similarity inference experiments
python run_toy_model_experiments.py --experiment direct_sim

# Run only indirect similarity inference experiments
python run_toy_model_experiments.py --experiment indirect_sim
```

---

## LLM Experiments (`llm_experiments/`)

These experiments simulate LLM agents playing Iterated Prisoner's Dilemma (IPD) games using the Gemini API.

### Running Gemini Experiments

Make sure to set the key for the Gemini API. You can run batches of experiments using `run_gemini_experiments.py`:

```bash
python run_gemini_experiments.py --experiment all --output_dir ./paper_output --api_key <GEMINI_API_KEY>
```

#### Command Line Arguments

- `--experiment`: The experiment batch to run. Choices are:
    - `direct_explicit`: Direct similarity inference with explicit prompts.
    - `direct_freeform`: Direct similarity inference with freeform prompts.
    - `indirect_explicit`: Indirect similarity inference with explicit prompts.
    - `indirect_freeform`: Indirect similarity inference with freeform prompts.
    - `all`: Run all of the above batches.
- `--output_dir`: Base directory to save results (default: `./results/gemini`).
- `--dry_run`: Run in dry run mode (uses dummy responses, no API calls, for testing only).
- `--api_key`: Gemini API key.
- `--model_id`: The Gemini model to use.
- `--seed`: Random seed.

### Expected Output

When you run an experiment, the output directory will contain:
- `metrics.csv`: CSV file containing the rewards, actions, and configuration for each round.
- `checkpoint.pkl`: Pickle file containing the experiment state for resuming.
- `env_seed.txt`: The seed used for the environment.
- `agent_seed.txt`: The seed used for the agent.

---

## Gemma Experiments

These experiments run local Gemma models using JAX. They require GPU support.

### Running Gemma Experiments

```bash
python run_gemma_experiments.py --experiment [direct_sim|indirect_sim|all] --output_dir ./results/gemma
```

#### Command Line Arguments

- `--experiment`: The experiment batch to run (`direct_sim`, `indirect_sim`, or `all`).
- `--output_dir`: Base directory to save results (default: `./results/gemma`).
- `--dry_run`: Run in dry run mode.
- `--seed`: Random seed.

---

## Citation

If you use this codebase or refer to the paper, please cite:

```bibtex
@article{meulemans2026gametheory,
  title={A game theory for foundation models shows new paths to rational cooperation},
  author={Meulemans, Alexander and Wo{\l}czyk, Maciej and Weis, Marissa A. and Nasser, Rajai and Rocca, Roberta and Kobayashi, Seijin and Lajoie, Guillaume and Steger, Angelika and Richards, Blake and Hutter, Marcus and Manyika, James and Saurous, Rif A. and Sacramento, Jo{\~a}o and Ag{\"u}era y Arcas, Blaise},
  journal={under review},
  year={2026}
}
```
DOI number: `10.5281/zenodo.25196834`

## License

This project is licensed under the Apache 2.0 License - see the LICENSE file for details.
