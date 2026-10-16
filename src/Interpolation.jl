# ============================================================================ #
# Interpolation Helpers
# ============================================================================ #

"""
    LogLogInterpolation{X, Y, I}(x::Vector{X}, y::Vector{Y}, itp::I)

Thin wrapper around a PCHIP interpolation from `FastInterpolations.jl`, where the interpolation is performed in log-log space.
This is useful for interpolating functions that are expected to follow a power-law behavior.

Construct via `LogLogInterpolation(x, y; kwargs...)`, which builds `itp` internally (all `x`, `y` must be positive).
"""
struct LogLogInterpolation{X, Y, I}
    x::Vector{X}
    y::Vector{Y}
    itp::I
end

"""
    LogLogInterpolation(x::Vector{X}, y::Vector{Y}; kwargs...)

Construct a `LogLogInterpolation` object from vectors of x and y values.
The interpolation is performed in log-log space, so all x and y values must be positive.
"""
function LogLogInterpolation(x, y; kwargs...)
    all(>(0), x) || throw(ArgumentError("All x values must be positive for LogLogInterpolation"))
    all(>(0), y) || throw(ArgumentError("All y values must be positive for LogLogInterpolation"))
    itp = pchip_interp(log.(x), log.(y); kwargs...)
    return LogLogInterpolation{eltype(x), eltype(y), typeof(itp)}(x, y, itp)
end

Base.show(io::IO, s::LogLogInterpolation) = print(io, "LogLogInterpolation(x=$(typeof(s.x)), y=$(typeof(s.y)), itp=$(s.itp))")

(s::LogLogInterpolation)(x::Real) = exp(s.itp(log(x)))
