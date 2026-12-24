# Large test: a 540 × 960 room with box-like obstacles, solved by up to three methods.
#   julia --project=. scripts/run_large.jl                        Double Oracle + static figure
#   julia --project=. scripts/run_large.jl 540 960 50 150 1       h  w  sensors  range  seed
#   … --plot-only                                                 reuse saved solutions (no re-solving)
#   … --compare                                                   also the Single Oracle
#   … --direct                                                    also the direct LP (can be very slow)
#   … --animate                                                   video 1 per method: one frame per iteration
#   … --playout [--steps=12]                                      video 2 per method: the robot walks each iteration
#   … --every=2                                                   videos: every 2nd iteration only
#   … --all-directions                                            each location in all 8 directions
# Outputs per method in figures/double/, figures/single/, figures/direct/:
#   static.png, static.pdf, iterations.mp4 (+ frames), playout.mp4 (+ frames)
using AdversarialMDPs
using Random, Printf, Plots, SparseArrays, Serialization, LinearAlgebra
const AM = AdversarialMDPs

const FACING = ["up", "down", "left", "right", "up-right", "down-right", "down-left", "up-left"]  # DIRECTIONS order
const NTOP   = 10                                    # shown one by one; the rest are "others"
const OUTDIR = joinpath(@__DIR__, "..", "figures")
const CMAP   = cgrad([:gray25, :white, :orange, :darkred], [0.0, 0.2, 0.6, 1.0])
const LABEL  = Dict("double" => "Double Oracle", "single" => "Single Oracle", "direct" => "Direct LP")

# ======================================== helpers ========================================

"""Room with random rectangular obstacles, and a clear square around the start and goal."""
function obstacle_room(rng::AbstractRNG, h::Int, w::Int;
                       n = round(Int, h * w / 9000), sides = 10:70, margin = 25)
    walls = fill(false, h, w)
    for _ in 1:n
        oh, ow = rand(rng, sides), rand(rng, sides)
        r, c   = rand(rng, 1:h-oh+1), rand(rng, 1:w-ow+1)
        walls[r:r+oh-1, c:c+ow-1] .= true
    end
    start = CartesianIndex(margin, margin)
    goal  = CartesianIndex(h - margin, w - margin)
    for x in (start, goal)
        walls[max(1, x[1]-margin):min(h, x[1]+margin), max(1, x[2]-margin):min(w, x[2]+margin)] .= false
    end
    return Room(walls, start, [goal])
end

"""Keep drawing maps until the goal can be reached from the start."""
function connected_room(rng::AbstractRNG, h::Int, w::Int)
    for attempt in 1:20
        room = obstacle_room(rng, h, w)
        v = value_iteration(room, get_move_cost_vector(room))
        v[AM.state_index(room, room.start)] < Inf && return room
        println("  map $attempt: goal unreachable, drawing another")
    end
    error("no connected map found")
end

"""Cells of the path stored in frequency vector `f`, in order from the start."""
function path_cells(room::Room, f::AbstractVector)
    nA   = length(ACTIONS)
    next = Dict{Int, Int}()                                # state → action taken there
    for idx in first(findnz(f))
        s, a = divrem(idx - 1, nA) .+ 1                    # undo sa_index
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

"""Expected observation cost of every cell: Σⱼ qⱼ ⋅ costⱼ(cell)."""
function expected_cost_map(room::Room, sensors::Vector{Sensor}, q::AbstractVector)
    Z = zeros(size(room.walls))
    for (j, s) in enumerate(sensors)
        q[j] < 1e-6 && continue
        R  = s.range
        lo = max(s.position - CartesianIndex(R, R), CartesianIndex(1, 1))
        hi = min(s.position + CartesianIndex(R, R), CartesianIndex(size(room.walls)))
        for cell in lo:hi
            Z[cell] += q[j] * AM.getting_observed_cost(room, s, cell)
        end
    end
    return Z
end

"""Share of free cells that at least one sensor can see."""
function coverage(room::Room, sensors::Vector{Sensor})
    seen = falses(size(room.walls))
    for s in sensors
        R  = s.range
        lo = max(s.position - CartesianIndex(R, R), CartesianIndex(1, 1))
        hi = min(s.position + CartesianIndex(R, R), CartesianIndex(size(room.walls)))
        for cell in lo:hi
            seen[cell] |= AM.is_visible(room, s, cell)
        end
    end
    return count(seen .& .!room.walls) / count(!, room.walls)
end

"""Load `(result, seconds)` from `path` when `reuse` and the file exists; otherwise run `solve`, time it and save it."""
function cached(solve::Function, path::String, reuse::Bool)
    if reuse && isfile(path)
        res, secs = deserialize(path)
        println("Loaded ", path)
    else
        secs = @elapsed res = solve()
        mkpath(dirname(path)); serialize(path, (res, secs))
    end
    return res, secs
end

"""Direct LP result as a one-step solution, so the same drawing code works:
its sensor mix q, and the robot's best reply to q as its path."""
function lp_as_solution(room::Room, adv::Adversary, lp)
    value = lp[1]
    q = max.(Vector{Float64}(lp[2]), 0.0); q ./= sum(q)
    c = mixed_cost(adv, q)
    f = best_response(room, c)
    j, _ = best_response(adv, f)
    J = collect(1:length(q))
    snap = (iter = 1, p = [1.0], q = q, J = J, f_new = 1, j_new = j, v_l = value, v_u = value)
    return (value = value, p = [1.0], q = q, F = [f], J = J,
            v_l = value, v_u = value, iter = 1, history = [snap])
end

"""Horizontal bars drawn as rectangles: bar i at height i, labels on the left, value at the end."""
function hbars(values, labels, colours; title = "", top_margin = 2Plots.mm, bottom_margin = 2Plots.mm)
    n = length(values)
    p = plot(; title = title, titlefontsize = 10, legend = false, grid = false, framestyle = :axes,
             yflip = true, ylims = (0.4, n + 0.6), yticks = (1:n, labels), ytickfontsize = 8,
             xlims = (0, 1.15), xticks = 0:0.25:1, xtickfontsize = 7,
             top_margin = top_margin, bottom_margin = bottom_margin)
    for i in 1:n
        v = values[i]
        plot!(p, Shape([0, v, v, 0], [i - 0.35, i - 0.35, i + 0.35, i + 0.35]);
              fillcolor = colours[i], linecolor = colours[i])
        annotate!(p, v + 0.02, i, text(@sprintf("%.2f", v), 7, :left))
    end
    return p
end

line!(p, cells; kw...) = plot!(p, [c[2] for c in cells], [c[1] for c in cells]; kw...)

"""Pause the video: copy the last saved frame `n` times (no redrawing)."""
function hold!(anim, n)
    last = joinpath(anim.dir, anim.frames[end])
    for _ in 1:n
        name = @sprintf("%06d.png", length(anim.frames) + 1)
        cp(last, joinpath(anim.dir, name))
        push!(anim.frames, name)
    end
end

"""Map with walls dark and cells shaded by `Z` on a fixed 0–20 scale."""
function base_map(room::Room, Z)
    h, w = size(room.walls)
    Z = copy(Z); Z[room.walls] .= -5.0
    return heatmap(Z; c = CMAP, clims = (-5, 20), yflip = true, aspect_ratio = :equal,
                   xlims = (0.5, w + 0.5), ylims = (0.5, h + 0.5), framestyle = :box, ticks = false,
                   legend = false, colorbar = false)
end

"""Sensors by status at one iteration: not tried (grey), tried (hollow red), in the mix (red), best reply (gold)."""
function draw_sensors!(pm, sensors, snap)
    tried = Set(snap.J)
    idle  = unique(s.position for (j, s) in enumerate(sensors) if !(j in tried))
    mixed = [j for j in snap.J if snap.q[j] > 1e-3]
    isempty(idle) || scatter!(pm, [c[2] for c in idle], [c[1] for c in idle]; ms = 3, color = :gray40,
                              markeralpha = 0.6, markerstrokewidth = 0)
    scatter!(pm, [sensors[j].position[2] for j in snap.J], [sensors[j].position[1] for j in snap.J];
             ms = 7, color = :white, markerstrokecolor = :crimson, markerstrokewidth = 1.5)
    isempty(mixed) || scatter!(pm, [sensors[j].position[2] for j in mixed], [sensors[j].position[1] for j in mixed];
                               ms = 7, color = :crimson, markerstrokecolor = :white, markerstrokewidth = 1)
    sj = sensors[snap.j_new].position
    scatter!(pm, [sj[2]], [sj[1]]; marker = :diamond, ms = 11, color = :gold, markerstrokecolor = :black)
    return pm
end

"""Bounds on the game value up to iteration `t`, on axes fixed for the whole video."""
function bounds_chart(vl, vu, t)
    n, lo, hi = length(vl), minimum(vl), maximum(vu)
    pad = 0.03 * max(hi - lo, 1.0)
    pb = plot(1:t, vu[1:t]; color = :crimson, lw = 2, label = @sprintf("upper %.1f", vu[t]),
              xlims = (1, max(n, 2)), ylims = (lo - pad, hi + pad), grid = false,
              legend = :topright, legendfontsize = 8, markershape = n == 1 ? :circle : :none,
              title = "Bounds on the game value", titlelocation = :left, titlefontsize = 11,
              xlabel = "iteration", ylabel = "cost", guidefontsize = 9,
              left_margin = 6Plots.mm, bottom_margin = 6Plots.mm)
    plot!(pb, 1:t, vl[1:t]; color = :royalblue, lw = 2, label = @sprintf("lower %.1f", vl[t]),
          markershape = n == 1 ? :circle : :none)
    return pb
end

# ===================================== static figure =====================================

function draw_figure(room::Room, sensors::Vector{Sensor}, sol, srange::Int; label = "Double Oracle")
    h, w   = size(room.walls)
    g      = room.goals[1]
    cols   = palette(:tab10)
    used   = sort(findall(>(1e-3), sol.p); by = i -> -sol.p[i])     # paths, most likely first
    active = sort(findall(>(1e-3), sol.q); by = j -> -sol.q[j])     # sensors, most likely first
    tp, ts = used[1:min(end, NTOP)], active[1:min(end, NTOP)]

    # ---- Map: walls dark; cells shaded by expected observation cost (scale fitted to the data) ----
    Z    = expected_cost_map(room, sensors, sol.q)
    zmax = max(maximum(Z), 1.0)
    Z[room.walls] .= -0.25 * zmax
    pm = heatmap(Z; c = CMAP, clims = (-0.25 * zmax, zmax), yflip = true, aspect_ratio = :equal,
                 xlims = (0.5, w + 0.5), ylims = (0.5, h + 0.5), framestyle = :box, ticks = false,
                 legend = false, colorbar = false)

    for i in setdiff(used, tp)                                     # rare paths: thin grey
        line!(pm, path_cells(room, sol.F[i]); lw = 1, color = :gray55)
    end
    for (r, i) in reverse(collect(enumerate(tp)))                  # top paths, P1 drawn last (on top)
        cells = path_cells(room, sol.F[i])
        lw = 1.5 + 8 * sol.p[i]
        line!(pm, cells; lw = lw + 2.5, color = :white)           # white edge for contrast
        line!(pm, cells; lw = lw, color = cols[r])
    end

    idle = unique(sensors[j].position for j in eachindex(sensors) if !(j in active))
    rare = setdiff(active, ts)
    isempty(idle) || scatter!(pm, [c[2] for c in idle], [c[1] for c in idle]; ms = 3,
                              color = :gray40, markeralpha = 0.6, markerstrokewidth = 0)
    isempty(rare) || scatter!(pm, [sensors[j].position[2] for j in rare], [sensors[j].position[1] for j in rare];
                              ms = 5, color = :lightcoral, markerstrokewidth = 0)
    scatter!(pm, [sensors[j].position[2] for j in ts], [sensors[j].position[1] for j in ts];
             ms = 9, color = :crimson, markerstrokecolor = :white, markerstrokewidth = 1.2)
    for (r, j) in enumerate(ts)                                    # number = row in the sensor chart
        p = sensors[j].position
        annotate!(pm, p[2], p[1], text("$r", 6, :white, :center))
    end
    scatter!(pm, [room.start[2]], [room.start[1]]; ms = 10, color = :limegreen,
             markerstrokecolor = :black, markerstrokewidth = 1.2)
    scatter!(pm, [g[2]], [g[1]]; marker = :star5, ms = 15, color = :gold, markerstrokecolor = :black)

    # ---- Key: invisible points (NaN) that only carry legend labels ----
    key = plot(; framestyle = :none, legend = :left, legendfontsize = 9, xlims = (0, 1), ylims = (0, 1),
               bottom_margin = 4Plots.mm)
    scatter!(key, [NaN], [NaN]; ms = 10, color = :limegreen, markerstrokecolor = :black, label = "start (robot)")
    scatter!(key, [NaN], [NaN]; marker = :star5, ms = 13, color = :gold, markerstrokecolor = :black, label = "goal")
    plot!(key, [NaN], [NaN]; lw = 4, color = cols[1], label = "robot path (width ∝ probability; grey = rare)")
    scatter!(key, [NaN], [NaN]; ms = 9, color = :crimson, markerstrokecolor = :white,
             label = "sensor used (number = bar; pale = rare)")
    scatter!(key, [NaN], [NaN]; ms = 4, color = :gray40, markeralpha = 0.6, markerstrokewidth = 0,
             label = "sensor never used")
    scatter!(key, [NaN], [NaN]; marker = :square, ms = 8, color = :orange, markerstrokewidth = 0,
             label = "watched area (darker = costlier)")
    scatter!(key, [NaN], [NaN]; marker = :square, ms = 8, color = :gray25, markerstrokewidth = 0, label = "wall")

    # ---- Bars: top NTOP each, the rest summed into "others" ----
    pv = Float64[sol.p[i] for i in tp]
    pl = ["P$r · $(Int(sum(sol.F[i]))) moves" for (r, i) in enumerate(tp)]
    pc = Any[cols[r] for r in eachindex(tp)]
    if length(used) > NTOP
        push!(pv, sum(sol.p[setdiff(used, tp)])); push!(pl, "$(length(used) - NTOP) other paths"); push!(pc, :gray55)
    end
    sv = Float64[sol.q[j] for j in ts]
    sl = ["S$r · $(Tuple(sensors[j].position)) faces $(FACING[sensors[j].direction])" for (r, j) in enumerate(ts)]
    sc = Any[:crimson for _ in ts]
    if length(active) > NTOP
        push!(sv, sum(sol.q[rare])); push!(sl, "$(length(rare)) other sensors"); push!(sc, :lightcoral)
    end
    pp = hbars(pv, pl, pc; title = "Robot: probability of each path",      bottom_margin = 8Plots.mm)
    pq = hbars(sv, sl, sc; title = "Adversary: probability of each sensor", top_margin = 6Plots.mm)

    summary = @sprintf("%s · %d × %d room · %d sensors (range %d) · game value %.1f · %d iterations",
                       label, h, w, length(sensors), srange, sol.value, sol.iter)
    return plot(pm, key, pp, pq; layout = @layout([a{0.70w} grid(3, 1, heights = [0.26, 0.34, 0.40])]),
                size = (1900, 1050), dpi = 220, plot_title = summary, plot_titlefontsize = 12)
end

# ============================ video 1: one frame per iteration ============================

"""One frame: the restricted game after iteration `snap.iter`, with the bounds so far."""
function draw_frame(room::Room, sensors::Vector{Sensor}, cellsF, snap, vl, vu, label)
    g, t = room.goals[1], snap.iter
    pm = base_map(room, expected_cost_map(room, sensors, snap.q))

    for i in eachindex(snap.p)                                     # every path found so far
        line!(pm, cellsF[i]; lw = 0.8, color = :gray60)
    end
    for i in eachindex(snap.p)                                     # the robot's current mix
        snap.p[i] < 1e-3 && continue
        line!(pm, cellsF[i]; lw = 1.5 + 8 * snap.p[i], color = :royalblue)
    end
    if snap.f_new ≤ length(cellsF)                                 # the robot's best reply this step
        line!(pm, cellsF[snap.f_new]; lw = 2, color = :black, linestyle = :dash)
    end
    draw_sensors!(pm, sensors, snap)
    scatter!(pm, [room.start[2]], [room.start[1]]; ms = 10, color = :limegreen, markerstrokecolor = :black)
    scatter!(pm, [g[2]], [g[1]]; marker = :star5, ms = 15, color = :gold, markerstrokecolor = :black)

    pb = bounds_chart(vl, vu, t)
    gap = max.(vu .- vl, 1e-6)
    pg = plot(1:t, gap[1:t]; color = :black, lw = 2, legend = false, grid = false,
              yscale = :log10, xlims = (1, max(length(vl), 2)), ylims = (1e-6, 2 * max(maximum(gap), 1.0)),
              markershape = length(vl) == 1 ? :circle : :none,
              title = "Gap between the bounds (log scale)", titlelocation = :left, titlefontsize = 11,
              xlabel = "iteration", ylabel = "upper − lower", guidefontsize = 9,
              left_margin = 6Plots.mm, bottom_margin = 6Plots.mm)

    key = plot(; framestyle = :none, legend = :left, legendfontsize = 8, xlims = (0, 1), ylims = (0, 1),
               title = "$label · iteration $t of $(length(vl))", titlelocation = :left, titlefontsize = 11)
    plot!(key, [NaN], [NaN]; lw = 4, color = :royalblue, label = "robot's current mix (width ∝ p)")
    plot!(key, [NaN], [NaN]; lw = 2, color = :black, linestyle = :dash, label = "robot's best reply this step")
    plot!(key, [NaN], [NaN]; lw = 1, color = :gray60, label = "paths found earlier")
    scatter!(key, [NaN], [NaN]; ms = 7, color = :crimson, markerstrokecolor = :white, label = "sensor in adversary's mix")
    scatter!(key, [NaN], [NaN]; ms = 7, color = :white, markerstrokecolor = :crimson, label = "sensor tried, weight 0")
    scatter!(key, [NaN], [NaN]; marker = :diamond, ms = 9, color = :gold, markerstrokecolor = :black,
             label = "adversary's best reply this step")
    scatter!(key, [NaN], [NaN]; ms = 3, color = :gray40, markerstrokewidth = 0, label = "sensor not tried yet")

    return plot(pm, pb, pg, key; layout = @layout([a{0.70w} grid(3, 1, heights = [0.34, 0.30, 0.36])]),
                size = (1600, 800), dpi = 100)            # even pixel sizes, as MP4 requires
end

"""outdir/iterations/ (000001.png, …) and outdir/iterations.mp4 at 2 frames per second."""
function animate_iterations(room::Room, sensors::Vector{Sensor}, sol, outdir, label; every = 1)
    (hasproperty(sol, :history) && !isempty(sol.history)) ||
        error("$label has no iteration history: run once without --plot-only")
    hist   = sol.history
    cellsF = [path_cells(room, f) for f in sol.F]            # trace every path once
    vl, vu = [s.v_l for s in hist], [s.v_u for s in hist]
    dir    = joinpath(outdir, "iterations")
    rm(dir; force = true, recursive = true); mkpath(dir)     # no stale frames from an earlier run
    picks  = unique([1:every:length(hist); length(hist)])     # always include the last iteration
    anim   = Animation(dir, String[])                         # frames are written straight into dir
    for (n, t) in enumerate(picks)
        frame(anim, draw_frame(room, sensors, cellsF, hist[t], vl, vu, label))
        n % 10 == 0 && println("  $label: iteration frame $n of $(length(picks))")
    end
    hold!(anim, 4)                                            # pause 2 s on the result
    mp4(anim, joinpath(outdir, "iterations.mp4"); fps = 2)
    println("Saved ", joinpath(outdir, "iterations.mp4"))
end

# ======================= video 2: the robot walks at every iteration =======================

"""One frame of iteration `snap.iter`: the robot `t` cells along its best reply `cells`."""
function draw_walk(room::Room, sensors::Vector{Sensor}, cellsF, snap, Zq, cells, t, cum, vl, vu, label)
    g, it, N = room.goals[1], snap.iter, length(vl)
    pm = base_map(room, Zq)                                        # the adversary's current mix

    for i in eachindex(snap.p)                                     # paths found so far
        line!(pm, cellsF[i]; lw = 0.8, color = :gray60)
    end
    for i in eachindex(snap.p)                                     # the robot's current mix, pale
        snap.p[i] < 1e-3 && continue
        line!(pm, cellsF[i]; lw = 1 + 6 * snap.p[i], color = :lightsteelblue)
    end
    draw_sensors!(pm, sensors, snap)
    scatter!(pm, [g[2]], [g[1]]; marker = :star5, ms = 15, color = :gold, markerstrokecolor = :black)

    here = cells === nothing ? room.start : cells[t]
    cells === nothing || t == 1 || line!(pm, cells[1:t]; lw = 3.5, color = :royalblue)   # trail
    scatter!(pm, [here[2]], [here[1]]; ms = 11, color = Zq[here] > 0 ? :red : :limegreen,
             markerstrokecolor = :black, markerstrokewidth = 1.5)

    pb = bounds_chart(vl, vu, it)

    n   = cells === nothing ? 1 : length(cells) - 1
    top = 1.05 * max(vu[it], cells === nothing ? 0.0 : cum[end])
    pc  = plot(; xlims = (0, n), ylims = (0, top), grid = false, legend = :topleft, legendfontsize = 8,
               title = "Robot's best reply: expected cost so far", titlelocation = :left, titlefontsize = 11,
               xlabel = "step", ylabel = "cost", guidefontsize = 9,
               left_margin = 6Plots.mm, bottom_margin = 6Plots.mm)
    cells === nothing || plot!(pc, 0:t-1, cum[1:t]; color = :royalblue, lw = 2.5, label = "this walk")
    hline!(pc, [vu[it]]; color = :crimson, linestyle = :dash, label = "upper bound")

    key = plot(; framestyle = :none, legend = :left, legendfontsize = 8, xlims = (0, 1), ylims = (0, 1),
               title = "$label · iteration $it of $N", titlelocation = :left, titlefontsize = 11)
    scatter!(key, [NaN], [NaN]; ms = 9, color = :limegreen, markerstrokecolor = :black, label = "robot (red = in a watched area)")
    plot!(key, [NaN], [NaN]; lw = 3.5, color = :royalblue, label = "robot's best reply, walked so far")
    plot!(key, [NaN], [NaN]; lw = 3, color = :lightsteelblue, label = "robot's current mix (width ∝ p)")
    plot!(key, [NaN], [NaN]; lw = 1, color = :gray60, label = "paths found earlier")
    scatter!(key, [NaN], [NaN]; ms = 7, color = :crimson, markerstrokecolor = :white, label = "sensor in adversary's mix")
    scatter!(key, [NaN], [NaN]; ms = 7, color = :white, markerstrokecolor = :crimson, label = "sensor tried, weight 0")
    scatter!(key, [NaN], [NaN]; marker = :diamond, ms = 9, color = :gold, markerstrokecolor = :black,
             label = "adversary's best reply")
    scatter!(key, [NaN], [NaN]; ms = 3, color = :gray40, markerstrokewidth = 0, label = "sensor not tried yet")

    return plot(pm, pb, pc, key; layout = @layout([a{0.70w} grid(3, 1, heights = [0.30, 0.32, 0.38])]),
                size = (1600, 800), dpi = 100)
end

"""outdir/playout/ and outdir/playout.mp4: at every iteration, the robot walks its best reply."""
function animate_walks(room::Room, sensors::Vector{Sensor}, sol, outdir, label; every = 1, steps = 12)
    (hasproperty(sol, :history) && !isempty(sol.history)) ||
        error("$label has no iteration history: run once without --plot-only")
    hist   = sol.history
    cellsF = [path_cells(room, f) for f in sol.F]
    vl, vu = [s.v_l for s in hist], [s.v_u for s in hist]
    dir    = joinpath(outdir, "playout")
    rm(dir; force = true, recursive = true); mkpath(dir)
    picks  = unique([1:every:length(hist); length(hist)])
    anim   = Animation(dir, String[])
    t0     = time()
    for (n, it) in enumerate(picks)
        snap = hist[it]
        Zq   = expected_cost_map(room, sensors, snap.q)           # once per iteration
        if snap.f_new ≤ length(cellsF)
            cells = cellsF[snap.f_new]
            cum   = [0.0; cumsum([hypot(Tuple(cells[k] - cells[k-1])...) + Zq[cells[k]] for k in 2:length(cells)])]
            for t in unique(round.(Int, range(1, length(cells); length = steps)))
                frame(anim, draw_walk(room, sensors, cellsF, snap, Zq, cells, t, cum, vl, vu, label))
            end
        else                                                       # last iteration: its path was not stored
            frame(anim, draw_walk(room, sensors, cellsF, snap, Zq, nothing, 1, Float64[], vl, vu, label))
        end
        hold!(anim, 4)                                             # short pause after each walk
        n % 10 == 0 && @printf("  %s: walk %d of %d (%.0f s so far)\n", label, n, length(picks), time() - t0)
    end
    hold!(anim, 48)                                                # pause 2 s on the result
    mp4(anim, joinpath(outdir, "playout.mp4"); fps = 24)
    println("Saved ", joinpath(outdir, "playout.mp4"))
end

# ========================================== main ==========================================

intflag(args, name, default) =
    (k = findfirst(startswith("--$name="), args); k === nothing ? default : parse(Int, split(args[k], "=")[2]))

function (@main)(args)
    mkpath(OUTDIR)
    saved = joinpath(OUTDIR, "large_solution.jls")
    reuse = "--plot-only" in args

    # ---- Double Oracle (always) ----
    if reuse
        isfile(saved) || error("No saved solution yet: run once without --plot-only")
        data = deserialize(saved)
        room, sensors, sol, srange = data[1:4]
        t_do = length(data) ≥ 5 ? data[5] : NaN               # older saves have no time
        println("Loaded the saved solution from ", saved)
    else
        nums   = filter(a -> !startswith(a, "--"), args)
        h      = length(nums) ≥ 1 ? parse(Int, nums[1]) : 540
        w      = length(nums) ≥ 2 ? parse(Int, nums[2]) : 960
        nsens  = length(nums) ≥ 3 ? parse(Int, nums[3]) : 50
        srange = length(nums) ≥ 4 ? parse(Int, nums[4]) : 150
        seed   = length(nums) ≥ 5 ? parse(Int, nums[5]) : 1
        rng    = Xoshiro(seed)

        println("Building a $h × $w room …")
        room    = connected_room(rng, h, w)
        sensors = "--all-directions" in args ? sensor_placements(rng, room, nsens, srange) :
                                               random_sensors(rng, room, nsens, srange)
        t_adv   = @elapsed adv = Adversary(room, sensors)
        @printf("Room:      %d × %d = %d cells, %.1f%% walls\n", h, w, h * w, 100 * count(room.walls) / (h * w))
        println("Robot:     start ", Tuple(room.start), " → goal ", Tuple(room.goals[1]), ", 16 actions")
        println("Adversary: ", length(sensors), " sensors at ", length(unique(s.position for s in sensors)),
                " locations, range ", srange, " cells, 90° cone")
        @printf("Coverage:  %.1f%% of free cells seen by at least one sensor\n", 100 * coverage(room, sensors))
        @printf("Cost vectors: %d entries each, built in %.1f s\n", length(adv.m), t_adv)

        println("Solving with the Double Oracle …")
        t_do = @elapsed sol = double_oracle(room, adv; record = true)
        @printf("Double Oracle: value %.4f, %d iterations, %.1f s\n", sol.value, sol.iter, t_do)
        serialize(saved, (room, sensors, sol, srange, t_do))
        for m in ("single", "direct")                          # old results belong to the old room
            rm(joinpath(OUTDIR, m, "solution.jls"); force = true)
        end
        println("Solution saved: redraw any time with --plot-only")
    end
    runs = Any[("double", sol, t_do)]

    # ---- The other two methods (on request) ----
    if "--compare" in args || "--direct" in args
        adv = Adversary(room, sensors)
        if "--compare" in args
            so, t_so = cached(joinpath(OUTDIR, "single", "solution.jls"), reuse) do
                println("Solving with the Single Oracle …")
                single_oracle(room, adv; record = true)
            end
            push!(runs, ("single", so, t_so))
        end
        if "--direct" in args
            ds, t_lp = cached(joinpath(OUTDIR, "direct", "solution.jls"), reuse) do
                println("Solving with the direct LP (this can take very long) …")
                lp_as_solution(room, adv, direct_lp(room, adv))
            end
            push!(runs, ("direct", ds, t_lp))
        end
    end

    # ---- Comparison table ----
    h, w = size(room.walls)
    println("\nComparison: $h × $w room, $(length(sensors)) sensors")
    @printf("  %-14s %12s %11s %10s %12s\n", "method", "value", "iterations", "seconds", "difference")
    for (name, s, secs) in runs
        @printf("  %-14s %12.4f %11d %10.1f %12.1e\n", LABEL[name], s.value, s.iter, secs, abs(s.value - sol.value))
    end
    println()

    # ---- Figures and videos, one folder per method ----
    every, steps = intflag(args, "every", 1), intflag(args, "steps", 12)
    for (name, s, _) in runs
        dir = joinpath(OUTDIR, name); mkpath(dir)
        fig = draw_figure(room, sensors, s, srange; label = LABEL[name])
        savefig(fig, joinpath(dir, "static.png"))
        savefig(fig, joinpath(dir, "static.pdf"))
        println("Saved ", joinpath(dir, "static.png"), " and the PDF beside it")
        "--animate" in args && animate_iterations(room, sensors, s, dir, LABEL[name]; every = every)
        "--playout" in args && animate_walks(room, sensors, s, dir, LABEL[name]; every = every, steps = steps)
    end
    return 0
end