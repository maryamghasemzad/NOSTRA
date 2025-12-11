## License

This project is licensed under the **MIT License** – see the [LICENSE.txt](LICENSE) file for details.


# **Overview**

## **NOSTRA** is a Python framework for two-objective Bayesian Optimization, specifically built for:

**Expensive**, **noisy**, and **low-data physical experiments**

Scenarios where a priori physical knowledge can improve the model

Applications requiring efficient discovery of Pareto-optimal solutions

**The method uses:**

    A priori informed Gaussian Process kernels

    A region-of-trust strategy that focuses sampling in areas with high probability of Pareto improvement

    A design that emphasizes data efficiency, particularly useful in physics, materials science, and engineering experiments

## Key Features

✔️ Two-objective Bayesian Optimization

✔️ A priori informed kernel-based Gaussian Processes

✔️ Region of trust for targeted sampling

✔️ Works with noisy, expensive, or scarce data

✔️ Built for scientific and engineering research

✔️ Modular and extendable structure

## Installation

Before running NOSTRA, install the required dependencies:

## PyDOE

```python
pip install pyDOE
```
## Scikit-Learn

```python
pip install scikit-learn
```


## Directory Configuration (IMPORTANT)

After downloading the package:

➡️ Update directory paths inside the code to point to where you store:

    Data

    Models

    Results

    NOSTRA modules

Look for variables such as:
```python

data_path = "your/path/here/"
model_path = "your/path/here/"
results_path = "your/path/here/"
```
## Conceptual Breakdown

## A Priori Informed Gaussian Processes

NOSTRA allows embedding physics knowledge or expected trends directly into kernel structures, improving predictive accuracy on noisy or sparse datasets.

## Region of Trust

The algorithm focuses sampling where the probability of Pareto improvement is highest, enabling:

    Lower evaluation cost

    Faster convergence

    Better adaptation to uncertainty

## Use Cases

    Plasma physics

    Mechanics & structural design

    Materials research

    Energy system optimization

    Any domain with expensive simulations or experiments

## Team

**Maryam Ghasemzadeh**

**Anton van Beek**

## Support & Assistance

Need help with NOSTRA?

➡️** Open an issue on our GitHub page**
Label it according to the relevant module or feature for faster responses.