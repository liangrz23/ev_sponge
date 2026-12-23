# ETs as Energy Sponge

Experiments of the EV-taxi charging-pricing paper. Run all commands from this directory.

First, download the large `G.npy` files that cannot be uploaded to GitHub directly. The current `g_data.zip` contains only the `exp_main` files. `G.npy` files for the other experiments will be uploaded tomorrow. After cloning, run:

```bash
python deploy.py
```

After downloading `G.npy`, run the experiments with the following commands:

| experiment | run | summarize |
|---|---|---|
| main comparison | `python -m exp_main.run_eval --policies pi_S,pi_S_dagger,pi_G,pi_F_35,pi_F_45,pi_F_55,pi_demand_follow,pi_kmeans,pi_stoch_mpc,pi_robust_mpc`<br>`python -m exp_main.run_eval --policies pi_ppo --out exp_main/results/raw_results_ppo.csv` | `python -m exp_main.summarize exp_main/results/raw_results.csv exp_main/results/raw_results_ppo.csv` |
| discount factor | `python -m exp_discount_factor.run_eval` | `python -m exp_discount_factor.summarize` |
| SOC discretization | `python -m exp_different_bin.run_eval` | `python -m exp_different_bin.summarize` |
| number of clusters | `python -m exp_different_center.run_eval` | `python -m exp_different_center.summarize` |
| active-fleet fluctuation | `python -m exp_active_fleet.run_eval` | `python -m exp_active_fleet.summarize` |
| external charging competition | `python -m exp_external_station.run_eval` | `python -m exp_external_station.summarize` |
| imperfect charging records | `python -m exp_imperfect_data.run_eval` | `python -m exp_imperfect_data.summarize` |
| one-step prediction | `python -m exp_one_step_prediction.run_eval` | `python -m exp_one_step_prediction.summarize` |
| state reconstruction | `python -m exp_state_reconstruction.run_eval` | `python -m exp_state_reconstruction.summarize` |

Each `run_eval` writes its raw results under `results/` in the experiment folder; `summarize` prints the table.
