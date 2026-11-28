# Belief-Driven Agentic Web Reconnaissance 


## Layout

```
implementation/
├── <agent core>              # the LLM-driven agentic recon pipeline
│   ├── main.py               #   orchestrator / entry point
│   ├── config.py, database.py, models.py
│   ├── llm_client.py, llm_logger.py, llm_agent.py
│   ├── planner_agent.py, tool_executor.py, parser_agent.py,
│   │   evaluator_agent.py, reporter_agent.py
│   └── scan_folder_manager.py, user_interface.py
├── Belief Refinement/        # belief-driven (Greedy EIG) approach
│   ├── belief_state.py            # belief state
│   ├── belief_driven_planner.py   # Greedy-EIG tool selector
│   ├── bayesian_network.py, bayesian_network_impl.py
│   └── config.py, metrics.py
└── simulation result/        # learned-model subsystem (model-based FVI + model-free DQN)
    ├── rl_selectors.py            # adapter: ports MB/MF selectors into the recon loop
    ├── model.py, belief.py, actions.py, policies.py, model.json
    ├── results/eval_rl_comparison.py            # ModelBased (FVI) + ModelFree (DQN/QMLP)
    ├── results/conditions/conditions_common.py
    └── eval/reveal/{reveal_common,reveal_policies,reveal_train}.py   # TRAINING
```

## How to run

1. **Install dependencies** (from this folder):
   ```bash
   pip install -r requirements.txt
   ```
   Optional CLI tools for active recon (the agent falls back to pure-Python
   equivalents if missing): `nmap`, `nuclei`, `subfinder`, `ffuf`, `whois`.

2. **Create a `.env`** in this folder with your API key(s):
   ```
   OPENAI_API_KEY=sk-...
   OPENAI_MODEL=gpt-4o
   # optional local model for the parser agent:
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_MODEL=mistral:latest
   ```

3. **Run the agent**
   ```bash
   python main.py
   ```
    Each run is written to a timestamped folder under `scans/`.

## Approaches

- **Belief-driven (Greedy EIG):** `Belief Refinement/belief_driven_planner.py` +
  `belief_state.py`. Selects tools by `score(a) = EIG(a) − λ·(cost/COST_MAX)` with
  **λ = 1** (equal weight to one unit of EIG and one normalized unit of cost).
- **Learned models:** `simulation result/rl_selectors.py` ports the trained **model-based**
  (fitted value iteration value net, `policies.MLP`) and **model-free**
  (DQN Q-net, `eval_rl_comparison.QMLP`) selectors into the recon loop.

### Learned models — training

The trained weights (`.pkl`) are **not included**. Train them from the sim subsystem:

```bash
cd "simulation result/eval/reveal"
python reveal_train.py          # writes mb_full.pkl / mf_full.pkl into _models/
```

`simulation result/rl_selectors.py` then loads `simulation result/eval/reveal/_models/{mb,mf}_full.pkl`
at deployment time. Requires `numpy`, `scipy`, `matplotlib` (in `requirements.txt`).
