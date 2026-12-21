# Code-for-Drilling-candidates-for-China-s-first-crewed-lunar-landing
Code for Drilling candidates for China's first crewed lunar landing: gravity and magnetic constraints
Code files
(1)magneticmodel.py
Establishment of the magnetic field model and forward modeling based on the model
(2)gravitydata.py
Read the GRGM1200L Bouguer spherical harmonic coefficients and calculate the regional gravity grid.
(3)figure1.py
Calculate the degree-450 Ravat (2020) surface magnetic field  from its coefficients and plot it with LOLA nearside elevation.
(4)figure2.py
Reads imagery, elevations, Bouguer gravity and radial magnetic field; calculate the four-scale gravity and magnetic gradients and their overlapping groups, and draw the four targets.  
(5)figure3.py
Calculates the three Bouguer potential derivatives from the gravity model coefficients and plots them at the four target windows.
(6)figure4.py
Calculate ideal-body lower bounds for the six thickness markers and assumed layer-top depths, and draw the four curves. 
(7)figure5.py
 Search the predicted 30-km total field for eight separate peaks, fit common magnetization directions and screens the solutions. Draw published poles and R01 on the WAC mosaic. 
(8)figureS1.py
Draw surface predictions of our, R20 and T15 models
(9)figureS2.py
Calculate and draw the regional second vertical derivative, tilt angle and normalized total horizontal derivative.
(10)figureS3.py
Repeat the direction-dependent local R01 least-squares fit on a pole grid and draw the residual-RMSE distribution.
(11)figureS4.py
Map southern pole estimates to their northern antipodes and draw the axes on a north-polar azimuthal equidistant projection.
(12)figureS5.py
Calculate slopes from SLDEM2015 and LOLA LDEM16, select stations by the 150-m neighbourhood P90 criterion, and map the stations over the four full-window slope fields.
(13)tables1.py        
Calculate Supplementary Table S1.
