# ============================================================================ #
# Interpolation Helpers
# ============================================================================ #

"""
    LogLogInterpolation{X, Y, I}(x::Vector{X}, y::Vector{Y}, itp::I)

Thin wrapper around a PCHIP interpolation from `FastInterpolations.jl`, where the interpolation is performed in log-log space.
This is useful for interpolating functions that are expected to follow a power-law behavior.
"""
struct LogLogInterpolation{X, Y, I}
    x::Vector{X}
    y::Vector{Y}
    itp::I
end

function LogLogInterpolation(x, y; kwargs...)
    all(>(0), x) || throw(ArgumentError("All x values must be positive for LogLogInterpolation"))
    all(>(0), y) || throw(ArgumentError("All y values must be positive for LogLogInterpolation"))
    itp = pchip_interp(log.(x), log.(y); kwargs...)
    return LogLogInterpolation{eltype(x), eltype(y), typeof(itp)}(x, y, itp)
end

(s::LogLogInterpolation)(x::Real) = exp(s.itp(log(x)))
