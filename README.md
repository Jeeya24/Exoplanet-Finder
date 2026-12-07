# Exoplanet-Finder
 A neural network that hunts for exoplanets in NASA’s Kepler data, then gets tested on TESS, a telescope it has never seen. A 1D convolutional neural network (PyTorch) classifies folded light-curve dips as real planets or false alarms, with zero retraining on the TESS side. 🔭🪐


 ## CNN Result
My from-scratch logistic regression reached 78% accuracy but let through 26 false positives that looked like planets in depth, duration and period. Adding the dip's shape with a 1D CNN raised accuracy to 87% and cut false alarms to 10, while recall stayed at about 88%.
