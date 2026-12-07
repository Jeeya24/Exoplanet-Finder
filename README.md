# Exoplanet-Finder
 A neural network that hunts for exoplanets in NASA’s Kepler data, then gets tested on TESS, a telescope it has never seen. A 1D convolutional neural network (PyTorch) classifies folded light-curve dips as real planets or false alarms, with zero retraining on the TESS side. 🔭🪐

# Exoplanet Finder

Telling real planets apart from false alarms in NASA Kepler data with a logistic regression
model and a neural network, then testing both on a different telescope (TESS).

![Example: a real planet vs. a false positive](results/clean_fold_steps.png)

## What it does
When a planet passes in front of its star, the star dims slightly. Many dips are fakes
(two stars eclipsing each other, noise). This project classifies 796 Kepler signals
(about half planets, half false positives) as real or fake.

## How
1. **Data:** NASA Exoplanet Archive (KOI table) + Kepler light curves via `lightkurve`
2. **Cleaning:** flatten the light curve, remove outliers, fold it on the orbital period, bin it to 201 points
3. **Logistic regression:** written in NumPy, with the gradient derived by hand,
   using dip depth, duration and period
4. **CNN:** PyTorch 1D convolutional network that looks at the shape of the dip plus the same 3 numbers
5. **Physics:** planet radius from R_planet = R_star × √depth, checked against NASA's values
6. **TESS test:** both models run on TESS data without retraining

**Tools:** Python, NumPy, pandas, Matplotlib, PyTorch, scikit-learn (to verify results), lightkurve

## Results
| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Logistic regression | 78% | 73% | 89% |
| CNN | 87% | 88% | 88% |
| CNN on TESS | _tbd_ | _tbd_ | _tbd_ |

- The CNN cut false alarms from 26 to 10. It learned that V-shaped dips are usually eclipsing stars.
- Its remaining mistakes are planet-shaped fakes and grazing planets. That information isn't in the dip.
- My radius formula matches NASA within 20% for 99% of planets. The ~8% overestimate comes from limb darkening.

## Next steps
- Add information outside the dip, e.g. centroid shifts, to catch planet-shaped fakes
- Train on more signals and on TESS data directly

## Repo
`notebooks/` steps 01–08 · `src/` cleaning and model code · `results/` plots and scores ·
[NOTES.md](NOTES.md) my working notes and findings for each step

*Logistic regression reference: [GeeksforGeeks](https://www.geeksforgeeks.org/machine-learning/understanding-logistic-regression/)*