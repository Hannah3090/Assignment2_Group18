# 46750 - Assignment 2: An Energy Community as a Flexibility Provider

This repository contains the code and results for Assignment 2. The implementation is divided into three main tasks corresponding to Questions 1, 2, and 3 of the assignment.

## Repository Structure

```text
.
├── data/                   # Input data files
├── figures/                # Generated figures and plots
├── results/                # Numerical results
├── src/                    # Source code for Question 1
├── Assignment2_Group18-edo/
│   ├── data/
│   ├── figures/
│   ├── results/
│   ├── src/
│   └── point2.py          # Main script for Question 2
├── main.py                # Main entry point for Question 1
├── point3_final.py        # Main script for Question 3 results
├── q3_plotting.py         # Plotting script for Question 3
├── requirements.txt
└── environment.yaml
```

## Installation

Create the environment using either:

```bash
conda env create -f environment.yaml
conda activate <environment_name>
```

or

```bash
pip install -r requirements.txt
```

---

# Question 1 - Contract Models and Settlement Analysis

All Question 1 analyses are executed through `main.py`.

The following functionalities are available:

### Generate numerical results

```bash
python main.py --q1-results
```

### Generate plots

```bash
python main.py --q1-plots
```

### Run tariff-discount sensitivity analysis

```bash
python main.py --q1-beta-sensitivity
```

### Run capacity-limit sensitivity analysis

```bash
python main.py --q1-cap-sensitivity
```

### Run settlement analysis

```bash
python main.py --q1-settlement
```

---

# Question 2 - Dynamic Pricing Scheme

All Question 2 computations, numerical results, figures, and sensitivity analyses are executed from a single script.

Navigate to the Question 2 folder and run:

```bash
python point2.py
```

This script automatically:

- Solves all Dynamic Pricing variants
- Generates numerical results
- Produces figures
- Performs sensitivity analysis
- Saves outputs to the corresponding results and figures folders

---

# Question 3 - Numerical Analysis

### Generate numerical results

Run:

```bash
python point3_final.py
```

This script produces all numerical results reported in Question 3.

### Generate plots

Run:

```bash
python q3_plotting.py
```

This script generates all figures used for Question 3.

---

# Outputs

Generated results are stored in:

```text
results/
```

Generated figures are stored in:

```text
figures/
```

---

# Authors

Group 18: Hannah Marie Huth - s243090, Sinem Kol Yildirim - s263879, Edoardo Rossi - s260490, David Ian Whitford - s260293
