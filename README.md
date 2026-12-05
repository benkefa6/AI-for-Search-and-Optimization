# AIOD – AI for Search & Optimisation
## UWE Bristol UFCE11-15-M Practical Skill Assessment (2026/27)

Portfolio implementing and comparing **Tabu Search** (Stage 1) and a **Genetic Algorithm** (Stage 2) on the Travelling Salesman Problem (TSP).

### Problem
Find the shortest closed tour that visits each of 50 cities exactly once and returns to the start.  
Distances are Euclidean, calculated from the coordinates in `data/cities.csv`.

---

### What was implemented and changed

| Component | Location | What was done |
|-----------|----------|---------------|
| Shared utilities | `src/tsp_utils.py` | Data loading, Euclidean distance matrix, tour length, random tour generation, and city subsetting for scalability tests |
| Tabu Search | `src/tabu_search.py` | 2-opt neighbourhood sampling, tabu list with tenure, aspiration criterion, early stopping on no improvement |
| Genetic Algorithm | `src/evolutionary_algorithm.py` | Order Crossover (OX), inversion mutation, tournament selection, elitism |
| Parameter tuning (TS) | `notebooks/tabu_parameter_tuning.ipynb` | Grid search over tabu tenure and neighbourhood size; final choice: tenure = 10, neighbourhood = 150 |
| Parameter tuning (GA) | `notebooks/ga_parameter_tuning.ipynb` | Grid search over population size, crossover rate and mutation rate; final choice: population = 80, crossover = 0.7, mutation = 0.3 |
| Full experiments (TS) | `notebooks/tabu_full_experiments.ipynb` | 1000 independent runs on 10/20/30/40/50 cities with tuned parameters |
| Full experiments (GA) | `notebooks/ga_full_experiments.ipynb` | 1000 independent runs on 10/20/30/40/50 cities with tuned parameters |
| Comparison | `notebooks/comparison_tabu_vs_ga.ipynb` | Loads latest result CSVs, produces side-by-side quality/runtime plots, statistical tests (Welch’s t-test, Mann–Whitney U), and box plots |
| Technical report | `AIOD_Technical_Report.docx` | Full report with tables, figures, statistical analysis, complexity discussion, and Generative AI declaration |

**Key changes from the initial skeletons**
- Neighbourhood sampling and tabu tenure made configurable and tuned.
- GA operators (OX, inversion, tournament, elitism) implemented and parameter-tuned.
- Stopping criteria and seeds made explicit and consistent within each algorithm.
- Full experimental protocol expanded from the minimum 30 runs to 1000 runs per size.
- Evaluation budget difference between algorithms documented as a limitation.
- Results automatically saved to timestamped CSVs in `results/`.

---

### Repository structure
```
data/
  cities.csv                     # 50 cities with X, Y coordinates
src/
  tsp_utils.py                   # Shared utilities
  tabu_search.py                 # Tabu Search implementation
  evolutionary_algorithm.py      # Genetic Algorithm implementation
notebooks/
  tabu_search_tsp.ipynb          # Stage 1 – basic usage & visualisation
  tabu_parameter_tuning.ipynb    # Stage 1 – parameter study
  tabu_full_experiments.ipynb    # Stage 1 – full protocol (1000 runs)
  evolutionary_algorithm_tsp.ipynb  # Stage 2 – basic usage
  ga_parameter_tuning.ipynb      # Stage 2 – parameter study
  ga_full_experiments.ipynb      # Stage 2 – full protocol (1000 runs)
  comparison_tabu_vs_ga.ipynb    # Side-by-side comparison & statistical tests
results/                         # Generated CSVs (raw runs and summaries)
figures/                         # Plots used in the report (optional)
AIOD_Technical_Report.docx       # Final technical report
README.md
```

---

### Setup
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install numpy pandas matplotlib jupyter scipy
```

### Quick start
```bash
# From the project root
python src/tsp_utils.py                 # smoke test data loading
python src/tabu_search.py               # single Tabu Search run
python src/evolutionary_algorithm.py    # single GA run
```

Open any notebook in `notebooks/` (they add `../src` to the path automatically).

---

### Final parameters used
| Algorithm | Parameter | Value |
|-----------|-----------|-------|
| Tabu Search | tabu_tenure | 10 |
| Tabu Search | neighbourhood_size | 150 |
| Tabu Search | max_iterations | 1000 |
| Tabu Search | max_no_improve | 200 |
| Genetic Algorithm | population_size | 80 |
| Genetic Algorithm | generations | 200 |
| Genetic Algorithm | crossover_rate | 0.7 |
| Genetic Algorithm | mutation_rate | 0.3 |
| Genetic Algorithm | tournament_size | 3 |
| Genetic Algorithm | elitism | 2 |

Seeds: Tabu Search base = 1000; Genetic Algorithm base = 2000.  
City subsets generated with seed = 42 so both algorithms saw identical instances.

---

### Experimental protocol
- 1000 independent runs per algorithm per city size (exceeds the required minimum of 30)
- Consistent stopping criteria within each algorithm
- Seeds recorded and reported
- Best, mean, and standard deviation of solution quality
- Scalability evaluation on 10, 20, 30, 40 and 50 cities
- Metrics: solution quality, runtime, convergence behaviour, robustness
- Statistical tests (Welch’s t-test and Mann–Whitney U) on the 50-city instance

---

### Recommended workflow
1. Run the parameter-tuning notebooks and confirm final settings.
2. Execute the full-experiment notebooks for both algorithms (`N_RUNS = 1000`).
3. Open `comparison_tabu_vs_ga.ipynb` to generate comparison plots and statistical tests.
4. Use the saved CSVs in `results/` and the figures for the technical report.

---

### Deliverables
- This GitHub repository (PEP 8, docstrings, meaningful commit history, README)
- 1500-word technical report (`AIOD_Technical_Report.docx`)
- 10-minute video demonstration

**Deadline**: 08 December 2026 (48-hour late window available)

---
*Academic integrity*: AI tools may be used to clarify concepts, debug, or improve code quality. All final content, design decisions, and understanding must be your own.
