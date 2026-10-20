"""
    profile(data::LymanDataModel, model_lin𝐏, params; fixed_params = (;), initial_params = (;), estimator = MAP(), solver = LBFGS(), prior = default_prior(), model_1D𝐏_args = (missing, missing), kwargs...)

Run a profile likelihood scan for the given `params` of the linear power spectrum model `model_lin𝐏` and the data `data`.
The `fixed_params` argument allows you to fix certain parameters during the optimization, while `initial_params` provides initial guesses for the optimization.
The `estimator` and `solver` arguments specify the optimization method and solver to use. The `prior` argument allows you to specify a prior distribution for the parameters.
The `model_1D𝐏_args` argument needs to be used to pass additional arguments to the 1D power spectrum model such as `LymanRedshiftMapping`. Additional keyword arguments can be passed to the optimization routine, such as `maxiters`.
"""
function profile(
        data::LymanDataModel, model_lin𝐏, params; fixed_params::NamedTuple = (;),
        initial_params::NamedTuple = (;), estimator = MAP(), solver = LBFGS(),
        prior = default_prior(), model_1D𝐏_args, kwargs...
    )
    # Compute the projected 1D power spectrum at 1-loop order for the given linear power spectrum parameters
    𝐏s1D = model_1D𝐏(model_lin𝐏 | params, model_1D𝐏_args...)()

    # Construct the full model with the computed 1D power spectrum and the specified prior, while fixing any parameters specified in `fixed_params`
    m = model_flux𝐏(
        data;
        model_1D𝐏 = model_1D𝐏(𝐏s1D),
        model_bias = model_bias(prior),
        model_metals = model_metals(prior),
        model_hcds = model_hcds(prior)
    ) | fixed_params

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
extract(sps::AbstractVector{<:ScanPoint{<:NamedTuple, <:Turing.Optimisation.ModeResult}}) = (first.(getproperty.(sps, :param)), last.(getproperty.(sps, :param)), getproperty.(getproperty.(sps, :mode), :lp))
extract(sps::AbstractMatrix{<:ScanPoint{<:NamedTuple, <:Turing.Optimisation.ModeResult}}) = (first.(getproperty.(sps, :param))[1, :], last.(getproperty.(sps, :param))[:, 1], getproperty.(getproperty.(sps, :mode), :lp))
extract(sps::AbstractVector{<:ScanPoint{<:NamedTuple, <:Real}}) = (first.(getproperty.(sps, :param)), last.(getproperty.(sps, :param)), getproperty.(sps, :mode))
extract(sps::AbstractMatrix{<:ScanPoint{<:NamedTuple, <:Real}}) = (first.(getproperty.(sps, :param))[1, :], last.(getproperty.(sps, :param))[:, 1], getproperty.(sps, :mode))

"""
    GridScan{NT}

A struct to hold the parameters for a grid scan, where `NT` is a NamedTuple. The `parameters` field is a matrix of NamedTuples representing the grid of parameter values to scan over.

Call as `(g::GridScan)(data::LymanDataModel, model_lin𝐏; kwargs...)` to run the scan, returning a `Matrix` of `ScanPoint`s.
"""
struct GridScan{NT <: NamedTuple} <: ScanType
    parameters::Matrix{NT}
end

Base.show(io::IO, g::GridScan) = print(io, "GridScan(parameters=$(propertynames(first(g.parameters)))")

"""
    (g::GridScan{NT})(data::LymanDataModel, model_lin𝐏; kwargs...) where {NT <: NamedTuple}

Run a grid scan over the parameters specified in `g.parameters` for the given `data` and `model_lin𝐏`. The results are returned as a vector of `ScanPoint` objects,
where each `ScanPoint` contains the parameter values and the corresponding mode result from profiling the log-likelihood or log-posterior.
"""
function (g::GridScan{NT})(data::LymanDataModel, model_lin𝐏; kwargs...) where {NT <: NamedTuple}
    # Pre-allocate output
    result = similar(g.parameters, ScanPoint{NT})

    # Pretty print a progress bar
    progress = Progress(length(g.parameters), 0.0, "Running grid scan over $(propertynames(first(g.parameters)))...")
    update!(progress, 0) # Needed to make the progressbar show up immeaditely

    Threads.@threads for (i, p) in collect(enumerate(g.parameters))
        # Profile the log-likelihood or log-posterior for the current parameter set
        mode = profile(data, model_lin𝐏, p; kwargs...)
        # Store the result in the output array
        result[i] = ScanPoint(p, mode)
        next!(progress)
    end
    finish!(progress)

    return result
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
    (l::LineScan{NT})(data::Union{LymanDataModel, Nothing}, model_lin𝐏; find_zero_args = (;), kwargs...) where {NT <: NamedTuple}

Run a line scan over the parameters specified in `l.parameters` for the given `data` and `model_lin𝐏`. The results are returned as a vector of `ScanPoint` objects,
where each `ScanPoint` contains the parameter values and the corresponding mode result from profiling the log-likelihood or log-posterior.
The `find_zero_args` keyword argument allows you to pass additional arguments to the root-finding method used to find the threshold crossing.
Additional keyword arguments can be passed to the profiling routine, see [`profile`](@ref).
"""
function (l::LineScan{NT})(data::Union{LymanDataModel, Nothing}, model_lin𝐏; find_zero_args = (;), kwargs...) where {NT <: NamedTuple}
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
    progress = ProgressMeter.Progress(length(l.parameters), 0.0, "Running line scan over $(props[2]) for each $(props[1])...")
    update!(progress, 0) # Needed to make the progressbar show up immeaditely

    Threads.@threads for (i, p) in collect(enumerate(l.parameters))
        # The slice we are computing right now
        slice = p[1]
        # Tuple of the range we are scanning over for the second parameter
        range = p[2]

        # Check if the threshold is crossed within the range, if not return the endpoint
        beginning, ending = first(range), last(range)
        mode_beginning = profile(data, model_lin𝐏, NamedTuple(zip(props, [slice, beginning])); kwargs...)
        mode_ending = profile(data, model_lin𝐏, NamedTuple(zip(props, [slice, ending])); kwargs...)

        if l.score(mode_ending, mode_beginning) < 0
            @debug "Threshold not crossed for $p, returning the endpoint"
            result[i] = ScanPoint(NamedTuple(zip(props, [slice, ending])), mode_ending)
            next!(progress)
            continue
        end

        # Find the crossing point where the score crosses zero using the specified root-finding method
        crossing = find_zero(
            x -> l.score(profile(data, model_lin𝐏, NamedTuple(zip(props, [slice, x])); kwargs...), mode_beginning),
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
