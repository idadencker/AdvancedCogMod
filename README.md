# Advanced Cognitive Modelling Portfolio Exam 2025:

This repository holds all the assignments for the Advanced Cognitive Modelling course. 


## Portfolio 1: Matching Pennies Game
This project implements and evaluates computational strategies for repeated zero-sum interactions in the Matching Pennies game using Python. Two strategy architectures are investigated: an asymmetrical Win-Stay-Lose-Shift (WSLS) agent, incorporating a conditional strategy switch after consecutive wins, and a memory-based agent using a sliding window of the opponent's previous five choices to predict subsequent actions.
Agent performance is evaluated through simulations against probabilistic random opponents and benchmark strategies. Analyses include action distributions, feedback patterns, and cumulative win rates across repeated trials. The project explores how reinforcement-based behavioural updating and finite-memory heuristics influence strategic performance in repeated competitive interactions.

## Portfolio 2: STAN model of matching pennies game
This project implements a Bayesian cognitive model in Stan to investigate memory dynamics and parameter recovery in repeated Matching Pennies interactions. An exponential decay memory mechanism is incorporated to model how agents update their choices based on opponents' previous actions, controlled by a forgetting parameter ranging from 0.1 to 0.9.
Simulated behavioural data from 120 trials against a biased random opponent (80% right-hand choices) is used to evaluate parameter recovery through Bayesian inference. Model performance is assessed using MCMC convergence diagnostics, trace plots, prior-posterior comparisons, posterior predictive checks, and choice propensity trajectories.
The model successfully recovered the simulated forgetting parameters across all nine conditions, with particularly accurate recovery for values between 0.6 and 0.8. The project demonstrates the application of probabilistic programming, Bayesian hierarchical modelling, and computational cognitive modelling to infer latent memory processes from behavioural data.

## Portfolio 3: Bayesian models for the Social Conformity experiment
This project applies Bayesian modelling in Stan to investigate how individuals integrate their own opinions and group opinions when making trustworthiness judgements. Using a social conformity experiment involving ratings of 153 faces, the project examines whether participants' second ratings are influenced more by their initial assessments or by group feedback.
Three simulated agents with different weighting strategies were modelled using simple and weighted Bayesian models. Model performance was evaluated through MCMC convergence diagnostics, parameter estimation, posterior analysis, and PSIS-LOO cross-validation. The weighted model outperformed the simple model and captured the opposing weighting patterns of self-focused and socially-focused agents, although it underestimated the true parameter values.
Finally, the weighted model was fitted to data from 40 healthy controls. The results indicated a stronger influence of participants' initial ratings (weight_direct = 0.82) than group opinions (weight_social = 0.151), suggesting that participants relied more on their own initial judgements when reassessing face trustworthiness.

## Portfolio 4: Alien Game
This project applies the Generalized Context Model (GCM), an exemplar-based computational model, to investigate how individuals learn to categorize stimuli based on feature similarity. Using the Alien Game, participants classify aliens as dangerous or non-dangerous based on five binary features: eyes, legs, body, arms, and colour.
The project implements the GCM in Stan and applies Bayesian parameter estimation to both simulated and empirical data. The model estimates feature-specific attention weights and a sensitivity parameter controlling how similarity decreases with distance. Model performance is evaluated through MCMC diagnostics, trace plots, and prior-posterior checks.
For the first experimental session, the model identified eyes and body as the most influential features in categorization, consistent with the underlying classification rule. In the empirical data, eyes received the highest attention weight (0.58), followed by body (0.25). The results demonstrate how Bayesian cognitive modelling can be used to infer latent attentional processes and examine how people learn category structures from experience.


