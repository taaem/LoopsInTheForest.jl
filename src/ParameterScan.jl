"""
    profile(data::LymanDataModel, model_lin𝐏, params; fixed_params = (;), initial_params = (;), estimator = MAP(), solver = LBFGS(), prior = default_prior(), model_1D𝐏_args = (missing, missing), kwargs...)

Run a profile likelihood scan for the given `params` of the linear power spectrum model `model_lin𝐏` and the data `data`.
The `fixed_params` argument allows you to fix certain parameters during the optimization, while `initial_params` provides initial guesses for the optimization.
The `estimator` and `solver` arguments specify the optimization method and solver to use. The `prior` argument allows you to specify a prior distribution for the parameters.
The `Ps1D` argument can be used to provide a precomputed 1D power spectrum for efficiency.
The `model_1D𝐏_args` argument needs to be used to pass additional arguments to the 1D power spectrum model such as `LymanRedshiftMapping`. Additional keyword arguments can be passed to the optimization routine, such as `maxiters`.
"""
function profile(
        data::LymanDataModel, model_lin𝐏, params; fixed_params::NamedTuple = (;),
        initial_params::NamedTuple = (;), estimator = MAP(), solver = LBFGS(),
        prior = default_prior(), model_1D𝐏_args, 𝐏s1D = missing,
        kwargs...
    )
    # Compute the projected 1D power spectrum at 1-loop order for the given linear power spectrum parameters
    if ismissing(𝐏s1D)
        𝐏s1D = model_1D𝐏(model_lin𝐏 | params, model_1D𝐏_args...)()
    end

    # Construct the full model with the computed 1D power spectrum and the specified prior, while fixing any parameters specified in `fixed_params`
    m = fix(
        model_flux𝐏(
            data;
            model_1D𝐏 = model_1D𝐏(𝐏s1D),
            model_bias = model_bias(prior),
            model_metals = model_metals(prior),
            model_hcds = model_hcds(prior)
        ), fixed_params
    )

    # Run optimizer
    mode = Turing.Optimisation.estimate_mode(
        m, estimator, solver;
        initial_params = InitFromParams(initial_params),
        kwargs...
    )

    return mode
end

"""
    profile(::Nothing, model_lin𝐏, params; estimator = MAP(), kwargs...)

For evaluating a scan on a compressed model, where we don't estimate against data, but rather just evaluate the log-likelihood or log-posterior of the model given the parameters.
The `estimator` argument specifies whether to compute the log-posterior (MAP) or log-likelihood (MLE), and all other keyword arguments are ignored.
"""
function profile(::Nothing, model_lin𝐏, params; estimator = MAP(), kwargs...)
    if estimator isa MAP
        return logjoint(model_lin𝐏 | params, (;))
    elseif estimator isa MLE
        return loglikelihood(model_lin𝐏 | params, (;))
    end
    error("Estimator $(estimator) not supported for profile with no data.")
end

"""
    ScanPoint{NT, M}

A single point in a parameter scan.

# Fields
- `param::NT`: NamedTuple of the scanned parameter values
- `mode::M`: Either a `Turing.Optimisation.ModeResult` from profiling, or a bare `Real` log-likelihood/log-posterior
"""
struct ScanPoint{NT <: NamedTuple, M <: Union{Turing.Optimisation.ModeResult, Real}}
    param::NT
    mode::M
end

Base.show(io::IO, sp::ScanPoint{<:NamedTuple, <:Turing.Optimisation.ModeResult}) = print(io, "ScanPoint(param=$(sp.param), mode=ModeResult(lp=$(sp.mode.lp), retcode=$(sp.mode.optim_result.retcode)))")
Base.show(io::IO, sp::ScanPoint{<:NamedTuple, <:Real}) = print(io, "ScanPoint(param=$(sp.param), mode=$(sp.mode))")

slim(sp::ScanPoint{<:NamedTuple, <:Turing.Optimisation.ModeResult}) = ScanPoint(sp.param, sp.mode.lp)

"""
    extract(sps::AbstractVector{<:ScanPoint{<:NamedTuple, <:Turing.Optimisation.ModeResult}}) -> (firstvals, lastvals, modes)
    extract(sps::AbstractMatrix{<:ScanPoint{<:NamedTuple, <:Turing.Optimisation.ModeResult}}) -> (firstvals, lastvals, modes)
    extract(sps::AbstractVector{<:ScanPoint{<:NamedTuple, <:Real}}) -> (firstvals, lastvals, lp)
    extract(sps::AbstractMatrix{<:ScanPoint{<:NamedTuple, <:Real}}) -> (firstvals, lastvals, lp)

Extracts the parameters and modes from a collection of `ScanPoint` objects, returning a tuple of parameter values and mode results. This is mostly useful for plotting.
"""
extract(sps::AbstractVector{<:ScanPoint{<:NamedTuple, <:Turing.Optimisation.ModeResult}}) = (first.(getproperty.(sps, :param)), getindex.(getproperty.(sps, :param), 2), getproperty.(getproperty.(sps, :mode), :lp))
extract(sps::AbstractMatrix{<:ScanPoint{<:NamedTuple, <:Turing.Optimisation.ModeResult}}) = (first.(getproperty.(sps, :param))[:, 1], getindex.(getproperty.(sps, :param), 2)[1, :], getproperty.(getproperty.(sps, :mode), :lp))
extract(sps::AbstractVector{<:ScanPoint{<:NamedTuple, <:Real}}) = (first.(getproperty.(sps, :param)), last.(getproperty.(sps, :param)), getproperty.(sps, :mode))
extract(sps::AbstractMatrix{<:ScanPoint{<:NamedTuple, <:Real}}) = (first.(getproperty.(sps, :param))[:, 1], last.(getproperty.(sps, :param))[1, :], getproperty.(sps, :mode))

"""
    GridScan{NT}

A struct to hold the parameters for a grid scan, where `NT` is a NamedTuple. The `parameters` field is a matrix of NamedTuples representing the grid of parameter values to scan over.
Includes a cache for storing computed 1D power spectra to avoid redundant calculations during the scan. Note that the cache might give the wrong result if `model_lin𝐏` changes.

Call as `(g::GridScan)(data::LymanDataModel, model_lin𝐏; kwargs...)` to run the scan, returning a `Matrix` of `ScanPoint`s.
"""
struct GridScan{NT <: NamedTuple, N} <: ScanType
    parameters::Array{NT, N}
    cache::Dict{Any, Dict{Any, Any}}
    lock::ReentrantLock
end

GridScan(parameters::Array{NT, N}) where {NT, N} = GridScan(parameters, Dict{Any, Dict{Any, Any}}(), ReentrantLock())

Base.show(io::IO, g::GridScan) = print(io, "GridScan(parameters=$(propertynames(first(g.parameters))), cachesize=$(length(g.cache)))")

"""
    (g::GridScan{NT})(data::LymanDataModel, model_lin𝐏; kwargs...) where {NT <: NamedTuple}

Run a grid scan over the parameters specified in `g.parameters` for the given `data` and `model_lin𝐏`. The results are returned as a vector of `ScanPoint` objects,
where each `ScanPoint` contains the parameter values and the corresponding mode result from profiling the log-likelihood or log-posterior.
"""
function (g::GridScan{NT})(data::LymanDataModel, model_lin𝐏; extra_vars = (;), model_1D𝐏_args = (missing,), kwargs...) where {NT <: NamedTuple}
    # Pre-allocate output
    result = similar(g.parameters, ScanPoint{NT})

    # one cache slot per grid point, per (redshifts, 1D arguments)
    store = lock(g.lock) do
        get!(() -> Dict{Any, Any}(), g.cache, model_1D𝐏_args)
    end

    m = model_lin𝐏 | extra_vars

    # Pretty print a progress bar
    progress = Progress(length(g.parameters); desc = "Running grid scan over $(propertynames(first(g.parameters)))...")
    update!(progress, 0) # Needed to make the progressbar show up immeaditely

    Threads.@threads for (i, p) in collect(enumerate(g.parameters))
        # Get cached value
        key = merge(extra_vars, p)
        𝐏s1D = lock(g.lock) do
            get(store, key, missing)
        end

        # Populate cache if missing
        if ismissing(𝐏s1D)
            𝐏s1D = model_1D𝐏(m | p, model_1D𝐏_args...)()
            lock(g.lock) do
                store[key] = 𝐏s1D
            end
        end

        # Profile the log-likelihood or log-posterior for the current parameter set
        mode = profile(data, model_lin𝐏, p; 𝐏s1D = 𝐏s1D, model_1D𝐏_args, kwargs...)
        # Store the result in the output array
        result[i] = ScanPoint(p, mode)
        next!(progress)
    end
    finish!(progress)

    return identity.(result)
end

"""
    LineScan{NT, F, M}

A struct to hold the parameters for a line scan, where `NT` is a NamedTuple of the parameters, `F` is a function to compute the score (e.g., Δχ²), and `M` is a root-finding method from `Roots.jl`.
The `parameters` field is a vector of NamedTuples representing the parameter values to scan over, where the first variable is expected to a number. This defines the line to scan the second parameter over.
The second parameter is expected to be a Tuple of two numbers, representing the range to scan over. The first of the two is expected to be at the maximum mode, or at the truth.
The `score` field is a function that computes the score for a given mode result compared against the truth, and the `method` field specifies the root-finding method to use for finding the threshold crossing.

Call as `(l::LineScan)(data, model_lin𝐏; find_zero_args = (;), kwargs...)` to run the scan, returning a `Vector` of `ScanPoint`s.
"""
struct LineScan{NT <: NamedTuple, F <: Function, M <: Roots.AbstractUnivariateZeroMethod} <: ScanType
    parameters::Vector{NT}
    score::F
    method::M
end

Base.show(io::IO, l::LineScan) = print(io, "LineScan(parameters=$(propertynames(first(l.parameters))), score=$(l.score), method=$(l.method))")

"""
    score_Δχ²(lp::Real, lp_ref::Real; offset = 0.0) -> Real

Computes the Δχ² score between two log-likelihood or log-posterior values, with an optional offset. The score is defined as -2 * (lp - lp_ref) - offset.
"""
score_Δχ²(lp::Real, lp_ref::Real; offset = 0.0) = -2 * (lp - lp_ref) - offset
score_Δχ²(mode::Turing.Optimisation.ModeResult, mode_ref::Turing.Optimisation.ModeResult; offset = 0.0) = score_Δχ²(mode.lp, mode_ref.lp; offset = offset)
"""
    score_sqrtΔχ²(mode::Turing.Optimisation.ModeResult, mode_ref::Turing.Optimisation.ModeResult; offset = 0.0) -> Real
    score_sqrtΔχ²(lp::Real, lp_ref::Real; offset = 0.0) -> Real

Computes the signed square root of the Δχ² score between two mode results, with an optional offset. The sign of the result indicates whether the mode is above or below the reference mode.
"""
function score_sqrtΔχ²(mode::Turing.Optimisation.ModeResult, mode_ref::Turing.Optimisation.ModeResult; offset = 0.0)
    Δ = score_Δχ²(mode, mode_ref)
    return copysign(sqrt(abs(Δ)), Δ) - sqrt(offset)
end

function score_sqrtΔχ²(lp::Real, lp_ref::Real; offset = 0.0)
    Δ = score_Δχ²(lp, lp_ref)
    return copysign(sqrt(abs(Δ)), Δ) - sqrt(offset)
end

"""
    (l::LineScan{NT})(data::Union{LymanDataModel, Nothing}, model_lin𝐏; find_zero_args = (;), nonfinite_score = 1.0e3, kwargs...) where {NT <: NamedTuple}

Run a line scan over the parameters specified in `l.parameters` for the given `data` and `model_lin𝐏`. The results are returned as a vector of `ScanPoint` objects,
where each `ScanPoint` contains the parameter values and the corresponding mode result from profiling the log-likelihood or log-posterior.
The `find_zero_args` keyword argument allows you to pass additional arguments to the root-finding method used to find the threshold crossing.
To stabilize the line search, the `nonfinite_score` keyword argument can be used to specify a score value to return when the score is non-finite or exceeds this value.
This can help avoid issues with non-finite scores during the scan for extreme parameter values.
Additional keyword arguments can be passed to the profiling routine, see [`profile`](@ref).
"""
function (l::LineScan{NT})(data::Union{LymanDataModel, Nothing}, model_lin𝐏; find_zero_args = (;), nonfinite_score = 1.0e3, kwargs...) where {NT <: NamedTuple}
    # Extract names of parameters, first is line name and second is profiled name
    props = propertynames(first(l.parameters))

    # Construct output Vector
    # Note: `M` (the `ScanPoint` mode type) isn't known ahead of time here, since it depends
    # on whether `profile` returns a `Turing.Optimisation.ModeResult` or a bare `Real`.
    # We therefore collect into a loosely-typed vector and narrow its eltype at the end,
    # so that the returned vector has a concrete `ScanPoint{T, M}` eltype (as required by
    # the `extract` methods) instead of the unbound `ScanPoint{T}` UnionAll.
    T = NamedTuple{Tuple(props), NTuple{length(props), typeof(first(first(l.parameters)))}}
    result = Vector{Any}(undef, length(l.parameters))

    # Pretty print a progress bar
    progress = Progress(length(l.parameters); desc = "Running line scan over $(props[2]) for each $(props[1])...")
    update!(progress, 0) # Needed to make the progressbar show up immeaditely

    # Construct a guarded score such that the root finder can't fail because the optimizer failed for extreme parameter values
    safescore(mode, mode_ref, at) = let s = l.score(mode, mode_ref)
        isfinite(s) && s <= nonfinite_score && return s
        isfinite(s) || @warn "Non-finite score at $at (lp = $(mode.lp)), treating as excluded" maxlog = 20
        return nonfinite_score
    end

    Threads.@threads for (i, p) in collect(enumerate(l.parameters))
        # The slice we are computing right now
        slice = p[1]
        # Tuple of the range we are scanning over for the second parameter
        range = p[2]

        # Check if the threshold is crossed within the range, if not return the endpoint
        beginning, ending = first(range), last(range)
        mode_beginning = profile(data, model_lin𝐏, NamedTuple(zip(props, [slice, beginning])); kwargs...)
        mode_ending = profile(data, model_lin𝐏, NamedTuple(zip(props, [slice, ending])); kwargs...)

        if safescore(mode_ending, mode_beginning, (slice, ending)) < 0
            @debug "Threshold not crossed for $p, returning the endpoint"
            result[i] = ScanPoint(NamedTuple(zip(props, [slice, ending])), mode_ending)
            next!(progress)
            continue
        end

        # Find the crossing point where the score crosses zero using the specified root-finding method
        crossing = find_zero(
            x -> safescore(profile(data, model_lin𝐏, NamedTuple(zip(props, [slice, x])); kwargs...), mode_beginning, (slice, x)),
            range, l.method; find_zero_args...
        )
        # Profile the log-likelihood or log-posterior at the crossing point
        # TODO: This can probably be optimized
        mode = profile(data, model_lin𝐏, NamedTuple(zip(props, [slice, crossing])); kwargs...)

        # Store the result in the output array
        result[i] = ScanPoint(NamedTuple(zip(props, [slice, crossing])), mode)
        next!(progress)
    end
    finish!(progress)

    return identity.(result)
end

"""
    WDMConstraintGridScan{NT, C}

A struct to hold the parameters for a grid scan with WDM constraints, where `NT` is a NamedTuple of the parameters and `C` is a Tuple of constraints.
The `parameters` field is a matrix of NamedTuples representing the grid of parameter values to scan over, and the `constraints` field is a Tuple of constraints to apply to each parameter set.
Call as `(g::WDMConstraintGridScan)(T²; kwargs...)` to run the scan, returning a `Matrix` of `ExclusionPoint`s.
"""
struct WDMConstraintGridScan{NT <: NamedTuple, N, C <: Tuple} <: ScanType
    parameters::Array{NT, N}
    constraints::C
end

WDMConstraintGridScan(g::GridScan, constraints...) = WDMConstraintGridScan(g.parameters, constraints)
WDMConstraintGridScan(parameters::Array{<:NamedTuple}, constraints...) = WDMConstraintGridScan(parameters, constraints)

Base.show(io::IO, g::WDMConstraintGridScan) = print(io, "WDMConstraintGridScan(parameters=$(propertynames(first(g.parameters))), constraints=$(nameof.(typeof.(g.constraints))))")

"""
    ExclusionPoint{NT, E}

A single point in a WDM constraint grid scan.

# Fields
- `param::NT`: NamedTuple of the scanned parameter values
- `exclusions::E`: A tuple of `LymanWDMExclusion` objects corresponding to the constraints applied to the parameter set
"""
struct ExclusionPoint{NT <: NamedTuple, E <: Tuple}
    param::NT
    exclusions::E
end

Base.show(io::IO, ep::ExclusionPoint{<:NamedTuple, <:Tuple}) = print(io, "ExclusionPoint(param=$(ep.param), exclusions=$(ep.exclusions))")

"""
    extract(eps::AbstractMatrix{ExclusionPoint}) -> (firstvals, lastvals, isexcluded)

Extracts the parameters and exclusion results from a collection of `ExclusionPoint` objects, returning a tuple of parameter values and a boolean array indicating whether each point is excluded by the constraints. This is mostly useful for plotting.
"""
extract(eps::AbstractMatrix{<:ExclusionPoint}; selector = all) = (first.(getproperty.(eps, :param))[:, 1], getindex.(getproperty.(eps, :param), 2)[1, :], map(e -> selector(getproperty.(e, :isexcluded)), (getproperty.(eps, :exclusions))))

"""
    (g::WDMConstraintGridScan{NT})(model_T²; kwargs...) where {NT}

Run a WDM constraint grid scan over the parameters specified in `g.parameters` for the given `model_T²`. The results are returned as a vector of `ExclusionPoint` objects,
where each `ExclusionPoint` contains the parameter values and the corresponding exclusions from the constraints applied to the parameter set. Additional keyword arguments can be passed to the constraint evaluation, see [`constraint`].
"""
function (g::WDMConstraintGridScan{NT})(model_T²; kwargs...) where {NT}
    # Pre-allocate output
    result = similar(g.parameters, ExclusionPoint{NT})

    # Pretty print a progress bar
    progress = Progress(length(g.parameters); desc = "Running WDM constraints grid scan over $(propertynames(first(g.parameters)))...")
    update!(progress, 0) # Needed to make the progressbar show up immeaditely

    Threads.@threads for (i, p) in collect(enumerate(g.parameters))
        # Calculate the exlusion for each constraint in the tuple
        exclusions = map(c -> constraint(c; T² = (model_T² | p)(), kwargs...), g.constraints)
        # Store the result in the output array
        result[i] = ExclusionPoint(p, exclusions)
        next!(progress)
    end
    finish!(progress)

    return identity.(result)
end
