# 

```@meta
CurrentModule = NRNucDMResponses
```

[`NRNucDMResponses.jl`](https://github.com/tgorordo/NRNucDMResponses.jl) computes the amplitude
for a dark matter (DM) particle to scatter off target nuclei using the NREFT formalism of 
[fitzpatrick_effective_2013, anand_model-independent_2014](@cite), with the inelastic
generalizations of [barello_inelastic_2014](@cite). Further generalization to non-spin-summed
matrix elements are provided - support for polarized targets/directional detection and excited nuclear
transitions are available but not currently well-tested.

Nuclear shell-model data-input supports both BIGSTICK [johnson_bigstickshellmodel_2025](@cite) format or
the format expected by the `dmformfactor` Mathematica package [anand_model-independent_2014](@cite).

DOCUMENTATION TODO
