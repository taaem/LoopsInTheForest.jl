```@setup code
using LoopsInTheForest
using CairoMakie
using MathTeXEngine
using LaTeXStrings
using FastInterpolations

CairoMakie.activate!(type = "svg")
set_texfont_family!(FontFamily("TeXGyrePagella"))
set_theme!(theme_latexfonts())
```

# Getting Started
```@contents
Pages = ["getting-started.md"]
Depth = 2:3
```

## Installation
Since this is not a registered Julia Package, please install manually using
```julia
using Pkg
Pkg.add(url="https://codeberg.org/taaem/LoopsInTheForest.jl")
```

## Solving the 1-Loop Matter Power Spectrum

This package does not include a linear power spectrum generator, so you need to supply your own
`P_L(k)` as a callable with a `.y` field holding the tabulated values, for example a
[`LogLogInterpolation`](@ref) built from your own `k`/`P(k)` samples. Here we use the BBKS
fitting formula (Bardeen, Bond, Kaiser & Szalay 1986) for the CDM transfer function, which gives a
somewhat physical turnover shape without requiring an external Boltzmann code:

```@example code
using LoopsInTheForest, FastInterpolations

ks = logrange(1e-3, 1e2; length = 300)

# BBKS example
Γ = 0.2
q = ks ./ Γ
T = @. log(1 + 2.34q) / (2.34q) * (1 + 3.89q + (16.1q)^2 + (5.46q)^3 + (6.71q)^4)^(-1 / 4)

# Primordial power spectrum
nₛ = 0.96
Aₛ = 2.0e4
pk = @. Aₛ * ks^nₛ * T^2

ps = LogLogInterpolation(ks, pk; extrap = Extrap(:extend))
```

### A single k-mode

Construct a [`OneLoopProblem`](@ref) for one wave number `k` and [`solve`](@ref) it. By default this
computes the combined (P13 + P22) one-loop correction using the IR-safe integrand for the density-density (`SPTδδ`) correlation:

```@example code
prob = OneLoopProblem(0.1, SPTδδ, ps)
retcode, p1loop = solve(prob)
```

Other correlations (`SPTδθ`, `SPTθθ`) can be selected via the `model` argument, and the diagram to
compute (`CombinedIRSafeD`, `P13μ`, `P22μ`, or `CombinedD`) via the `diagram` keyword.

### Many k-modes and models at once

For a full power spectrum, use a [`OneLoopBatchProblem`](@ref) to compute and interpolate the
one-loop correction over a grid of `k` values and models in parallel:

```@example code
ks_eval = logrange(1e-2, 1e1; length = 50)
batch = OneLoopBatchProblem(ks_eval, (SPTδδ, SPTδθ, SPTθθ), ps)
sol = solve(batch)
```

`sol.u` is a matrix of interpolations, one per `(power spectrum, model)` combination, each callable
over `k`, e.g. `sol.u[1, 1](0.1)` for the `SPTδδ` result at `k = 0.1`.

## Plotting the Result

Since `sol.u` entries are callables over `k`, they can be evaluated on any plotting grid and
compared directly against the linear spectrum, here using [CairoMakie](https://docs.makie.org/).
To compare the two one-loop diagrams individually (rather than their `CombinedD` sum), run a
separate batch for each diagram via the `diagrams` keyword and add the results yourself
(`p1loop = P13 + P22`). Note that `P13` is conventionally negative at low `k` while `P22` is
positive, so the combined one-loop term can itself be negative — we therefore plot `abs` values
where needed to keep everything visible on the log-log axis:

```@example code
using CairoMakie, LaTeXStrings, FastInterpolations

sol_P13 = solve(OneLoopBatchProblem(ks_eval, (SPTδδ,), ps; diagrams = (P13μ,)))
sol_P22 = solve(OneLoopBatchProblem(ks_eval, (SPTδδ,), ps; diagrams = (P22μ,)))
p1loop = sol.u[1, 1].(ks_eval)

f = Figure()
ax = Axis(f[1, 1]; xscale = log10, yscale = log10, xlabel = L"k\quad[h/\mathrm{Mpc}]", ylabel = L"P(k)")
xlims!(ax, 1e-2, 1e1)
lines!(ax, ks_eval, ps.(ks_eval); label = L"P_\mathrm{lin}")
lines!(ax, ks_eval, ps.(ks_eval) .+ p1loop; label = L"P_\mathrm{lin} + P_\mathrm{1-loop}")
lines!(ax, ks_eval, abs.(p1loop); label = L"|P_\mathrm{1-loop}|", linestyle = :dashdot)
lines!(ax, ks_eval, abs.(sol_P13.u[1, 1].(ks_eval)); label = L"|P_{13}|", linestyle = :dash)
lines!(ax, ks_eval, sol_P22.u[1, 1].(ks_eval); label = L"P_{22}", linestyle = :dot)
axislegend(ax)
f
```

Note that the BBKS formula and normalization above are illustrative only — for real analyses you
should supply `P_L(k)` from an actual Boltzmann code (e.g. CAMB or CLASS).
