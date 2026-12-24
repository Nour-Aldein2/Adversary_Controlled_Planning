# Figure 1: the robot's mixed strategy over paths (A) and the adversary's
# four most likely sensor placements (B–E).
#   julia --project=. scripts/run_render.jl
using AdversarialMDPs
using Random, Plots
const AM = AdversarialMDPs

"""Cells of the path stored in frequency vector `f`, in order from the start."""
function path_cells(room::Room, f::AbstractVector)
    nA   = length(ACTIONS)
    next = Dict{Int, Int}()                               # state → action taken there
    for idx in findall(!iszero, f)
        s, a = divrem(idx - 1, nA) .+ 1                   # undo sa_index
        next[s] = a
    end
    s, cells = AM.state_index(room, room.start), [room.start]
    while haskey(next, s)
        cell = AM.cell_of(room, s) + ACTIONS[next[s]]
        push!(cells, cell)
        s = AM.state_index(room, cell)
    end
    return cells
end

"""One number per cell: walls −10, free 0, watched cells their observation cost."""
cost_map(room, sensor = nothing) =
    [room.walls[c] ? -10.0 : sensor === nothing ? 0.0 : AM.getting_observed_cost(room, sensor, c)
     for c in CartesianIndices(room.walls)]

const CMAP = cgrad([:black, :white, :gold, :red], [0.0, 1/3, 2/3, 1.0])

draw_map(Z; title = "") = heatmap(Z; c = CMAP, clims = (-10, 20), yflip = true, title = title,
                                  aspect_ratio = :equal, colorbar = false, legend = false,
                                  framestyle = :none)

function (@main)(args)
    h, w  = 30, 40
    rng   = Xoshiro(7)
    goals = [CartesianIndex(h, w), CartesianIndex(1, w), CartesianIndex(h, w ÷ 2)]  # three goals
    room  = create_random_room(rng, h, w, CartesianIndex(1, 1), goals)
    sensors = sensor_placements(rng, room, 4, 6)          # 4 locations × 8 directions, as in Fig. 1
    adv   = Adversary(room, sensors)
    sol   = double_oracle(room, adv)
    println("Value ", round(sol.value; digits = 2), ": ", length(sol.F), " paths, ",
            length(sol.J), " sensors considered")

    # A: paths, line width ∝ probability ("The widths of the trajectories correspond to the probability")
    pA = draw_map(cost_map(room); title = "A: robot's mixed strategy")
    for (i, f) in enumerate(sol.F)
        sol.p[i] < 1e-3 && continue
        cells = path_cells(room, f)
        plot!(pA, [c[2] for c in cells], [c[1] for c in cells]; lw = 1 + 12 * sol.p[i], color = :royalblue)
    end
    spots = unique(s.position for s in sensors)
    scatter!(pA, [c[2] for c in spots], [c[1] for c in spots]; marker = :x, ms = 6, color = :red)
    scatter!(pA, [room.start[2]], [room.start[1]]; marker = :circle, ms = 6, color = :green)
    scatter!(pA, [g[2] for g in goals], [g[1] for g in goals]; marker = :star5, ms = 8, color = :purple)

    # B–E: the four sensor placements with the largest q
    top = sortperm(sol.q; rev = true)[1:4]
    pBE = map(top) do j
        p = draw_map(cost_map(room, sensors[j]); title = "q = $(round(sol.q[j]; digits = 2))")
        scatter!(p, [sensors[j].position[2]], [sensors[j].position[1]]; marker = :x, ms = 6, color = :red)
    end

    fig = plot(pA, pBE...; layout = @layout([a{0.5w} grid(2, 2)]), size = (1300, 600))
    out = joinpath(@__DIR__, "..", "figures"); mkpath(out)
    savefig(fig, joinpath(out, "figure1.png"))
    println("Saved figures/figure1.png")
    return 0
end