# Plots.jl recipes for 2D fields, and GIFs made while the simulation runs (issue #172).
#
# - `heatmap(sim, :vorticity)`, `plot(field)`, `contourf(sim, :speed)`: a user recipe that draws what
#   `field2d` returns (the quantities and axes are defined there, without drawing), and the outline of
#   the bodies as a zero contour on top.
# - `gif(sim, :vorticity, "out.gif"; frames, every)`: steps the simulation between frames with
#   `@animate`; `gif(advance!, source, name, path)` for custom stepping (coupled fields).
#
# Plots consumes the keywords `grid` (axis grid lines) and `shape` (an alias of `markershape`) before a
# recipe sees them, so the recipe takes `coordinates = grid` and `outline = shape` instead.
module LatticeBoltzmannPlotsExt

using LatticeBoltzmann
using LatticeBoltzmann: _FieldSource, _default_field, _field_label
using Plots

@recipe function f(src::_FieldSource, name::Symbol = _default_field(src);
                   coordinates = nothing, slice = nothing, outline = true)
    d = field2d(src, name; coordinates, slice, outline)
    aspect_ratio --> :equal
    xlabel --> d.xlabel
    ylabel --> d.ylabel
    ## in the title: GR draws a colour bar title over the tick labels
    title --> d.label
    xlims --> d.xlims
    ylims --> d.ylims
    if name === :vorticity
        ## zero vorticity in the middle of a diverging colour map
        m = maximum(v -> isfinite(v) ? abs(v) : 0.0, d.values; init = 0.0)
        seriescolor --> :balance
        m > 0 && (clims --> (-m, m))
    end
    @series begin
        seriestype --> :heatmap
        label --> ""
        ## Plots reads z[row, column] as z[y, x]
        d.x, d.y, permutedims(d.values)
    end
    ## the outline of the bodies, on top
    if d.outline !== nothing
        o = d.outline
        @series begin
            seriestype := :contour
            levels := [0.0]
            seriescolor := :black
            linewidth --> 1.5
            colorbar_entry := false
            label := ""
            o.x, o.y, permutedims(o.level)
        end
    end
end

"""
    gif(source, name, path; frames = 50, every = 10, fps = 15, kwargs...)
    gif(advance!, source, name, path; frames = 50, fps = 15, kwargs...)

Run `source` (a `Simulation`, `ScalarField`, `PhaseField` or `TwoPhase`) and write a GIF of the field
`name` (see `field2d`) to `path`. The first frame is the current state; between frames the
simulation advances by `step!(source, every)`, or by `advance!(source)` in the second form (for
example to step a `Simulation` and a `ScalarField` coupled to it). The other keywords go to
`heatmap` (`coordinates`, `outline`, `slice`, `clims`, ...); the title shows the step count unless
`title` is given. Returns the `Plots.AnimatedGif`.
"""
function Plots.gif(src::_FieldSource, name::Symbol, path::AbstractString;
                   frames::Integer = 50, every::Integer = 10, kwargs...)
    every >= 1 || throw(ArgumentError("every must be at least 1: $every"))
    return Plots.gif(s -> step!(s, every), src, name, path; frames, kwargs...)
end

function Plots.gif(advance!, src::_FieldSource, name::Symbol, path::AbstractString;
                   frames::Integer = 50, fps::Real = 15, loop::Integer = 0, kwargs...)
    frames >= 1 || throw(ArgumentError("frames must be at least 1: $frames"))
    label = _field_label(src, name, get(kwargs, :slice, nothing))
    anim = @animate for k in 1:frames
        k > 1 && advance!(src)
        heatmap(src, name; title = "$label, step $(src.nsteps)", kwargs...)
    end
    return Plots.gif(anim, path; fps, loop, show_msg = false)
end

end
