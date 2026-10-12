# ============================================================================ #
# Interpolation Helpers
# ============================================================================ #

struct LogSpline{T, I <: DataInterpolations.AbstractInterpolation{T}} <: DataInterpolations.AbstractInterpolation{T}
    _itp::I
end

function LogSpline(u::AbstractVector, t::AbstractVector; kwargs...)
    all(>(0), u) || throw(ArgumentError("All u values must be positive for LogSpline"))
    all(>(0), t) || throw(ArgumentError("All t values must be positive for LogSpline"))
    itp = PCHIPInterpolation(log.(u), log.(t); kwargs...)
    return LogSpline{eltype(u), typeof(itp)}(itp)
end

(s::LogSpline)(x::Real) = exp(s._itp(log(x)))

function Base.getproperty(s::LogSpline, sym::Symbol)
    if sym === :u
        return exp.(getfield(s, :_itp).u)
    elseif sym === :t
        return exp.(getfield(s, :_itp).t)
    else
        return getfield(s, sym)
    end
end
