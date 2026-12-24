# Reproduces Table 1 and Figure 2: problems A–G are one map at finer and finer resolution.
#   julia --project=. scripts/run_benchmark.jl                 all problems, direct LP on all
#   … --no-lp                                                  skip the direct LP
#   … --runs=5                                                 mean of 5 timed runs, as in the paper
#   … --only=ABD                                               only these problems
#   … --range=12 --seed=1                                      sensor range on the 54 × 45 grid; seed
# Outputs: results/table1.txt and figures/figure2.png
using AdversarialMDPs
using Random, Printf, Plots
const AM = AdversarialMDPs

const PROBLEMS = [  # name, rows, cols, k   (Table 1)
    ("A",  54,  45,  32), ("B",  54,  45, 328), ("C",  94,  79, 136), ("D", 135, 113,  32),
    ("E", 135, 113,  92), ("F", 269, 226,  16), ("G", 269, 226,  32)]
const PAPER = Dict(  # (Double s, Double iterations, Single s, LP s): Table 1; Single read by eye from Figure 2
    "A" => (1.9, 15, 5.0, 56.8),     "B" => (8.4, 47, 52.0, 104.2),   "C" => (10.5, 30, 67.0, 2835.4),
    "D" => (10.2, 14, 30.0, 1266.0), "E" => (18.3, 30, 97.0, 8713.0), "F" => (39.8, 17, 70.0, NaN),
    "G" => (41.1, 15, 124.0, NaN))
const ROOT   = joinpath(@__DIR__, "..")
const HB, WB = 54, 45                                   # base grid

"""The 54 × 45 base map: outer walls, a few obstacles, start at the top left, three goals (as in Figure 1)."""
function base_map()
    walls = fill(false, HB, WB)
    walls[[1, HB], :] .= true
    walls[:, [1, WB]] .= true
    walls[14:16, 10:20] .= true
    walls[20:34, 27:29] .= true
    walls[26:30, 12:14] .= true
    walls[38:40, 20:36] .= true
    walls[44:50, 6:8]   .= true
    return walls, CartesianIndex(5, 6), [CartesianIndex(52, 3), CartesianIndex(41, 25), CartesianIndex(41, 31)]
end

"""Base index (1:nb) that fine index t (1:n) falls in."""
coarse(t, n, nb) = clamp(cld(t * nb, n), 1, nb)

"""Fine index at the middle of the block of fine indices that base index b covers."""
function fine(b, nb, n)
    block = [t for t in 1:n if coarse(t, n, nb) == b]
    return block[cld(length(block), 2)]
end

"""A base cell moved to the h × w grid."""
fine_cell(x::CartesianIndex{2}, h, w) = CartesianIndex(fine(x[1], HB, h), fine(x[2], WB, w))

"""The base map at h × w cells: each fine cell copies the base cell it falls in."""
function room_at(h, w)
    bw, bstart, bgoals = base_map()
    walls = [bw[coarse(r, h, HB), coarse(c, w, WB)] for r in 1:h, c in 1:w]
    room  = Room(walls, fine_cell(bstart, h, w), [fine_cell(g, h, w) for g in bgoals])
    v = value_iteration(room, get_move_cost_vector(room))
    v[AM.state_index(room, room.start)] < Inf || error("$h × $w: no goal can be reached")
    return room
end

"""Free base cells in a seeded random order. A problem with L locations takes the first L,
so problems with the same k share the same sensor locations."""
function base_locations(seed)
    bw, bstart, bgoals = base_map()
    free = [x for x in CartesianIndices(bw) if !bw[x] && x != bstart && !(x in bgoals)]
    return shuffle(Xoshiro(seed), free)
end

"""k placements: ⌈k/8⌉ locations × 8 directions, the first k kept. Range scales with the grid."""
function sensors_for(locs, k, h, w, range_base)
    R = max(2, round(Int, range_base * h / HB))
    S = [Sensor(fine_cell(x, h, w), d, R) for x in locs[1:cld(k, 8)] for d in 1:length(DIRECTIONS)]
    return S[1:k], R
end

"""Mean wall time of `runs` calls of `solve()`, and the last result."""
function timed(solve, runs)
    total, res = 0.0, nothing
    for _ in 1:runs
        total += @elapsed res = solve()
    end
    return res, total / runs
end

"""Grouped bars on a log scale, drawn as rectangles. `series` holds (values, colour, label); NaN is skipped."""
function log_bars(names, series; title = "")
    n, m = length(names), length(series)
    vals = [v for (vs, _, _) in series for v in vs if !isnan(v)]
    lo   = 10.0^floor(log10(max(minimum(vals), 1e-4)))
    hi   = 10.0^ceil(log10(maximum(vals) * 2))
    p = plot(; yscale = :log10, ylims = (lo, hi), xlims = (0.4, n + 0.6), xticks = (1:n, names),
             xlabel = "Problem", ylabel = "Time in seconds (log scale)", grid = :y, legend = :topleft,
             title = title, titlelocation = :left)
    wbar = 0.8 / m
    lab(v) = v < 10 ? @sprintf("%.1f", v) : @sprintf("%.0f", v)
    for (s, (vs, colour, label)) in enumerate(series)
        shown = false
        for i in 1:n
            v = vs[i]
            isnan(v) && continue
            x0 = i - 0.4 + (s - 1) * wbar
            plot!(p, Shape([x0, x0 + wbar, x0 + wbar, x0], [lo, lo, v, v]);
                  fillcolor = colour, linecolor = colour, label = shown ? "" : label)
            annotate!(p, x0 + wbar / 2, v * 1.25, text(lab(v), 6, :center))
            shown = true
        end
    end
    return p
end

intflag(args, name, default) =
    (k = findfirst(startswith("--$name="), args); k === nothing ? default : parse(Int, split(args[k], "=")[2]))

function (@main)(args)
    runs  = intflag(args, "runs", 1)
    rbase = intflag(args, "range", 12)
    seed  = intflag(args, "seed", 1)
    ko    = findfirst(startswith("--only="), args)
    only  = ko === nothing ? "ABCDEFG" : uppercase(split(args[ko], "=")[2])
    do_lp = !("--no-lp" in args)
    locs  = base_locations(seed)

    println("Warming up (compiling, not timed) …")
    wroom = room_at(HB, WB)
    wS, _ = sensors_for(locs, 32, HB, WB, rbase)
    wadv  = Adversary(wroom, wS)
    double_oracle(wroom, wadv); single_oracle(wroom, wadv)
    do_lp && direct_lp(wroom, wadv)

    rows = []
    for (name, h, w, k) in PROBLEMS
        occursin(name, only) || continue
        room = room_at(h, w)
        S, R = sensors_for(locs, k, h, w, rbase)
        adv  = Adversary(room, S)
        @printf("%s: %d × %d, k = %d, range %d … ", name, h, w, k, R); flush(stdout)
        sgl, tS = timed(() -> single_oracle(room, adv), runs)
        dbl, tD = timed(() -> double_oracle(room, adv), runs)
        tL = NaN
        if do_lp                                               # every problem, F and G too
            lp, tL = timed(() -> direct_lp(room, adv), runs)
            abs(lp[1] - dbl.value) < 1e-4 || @warn "$name: direct LP value differs" lp[1] dbl.value
        end
        abs(sgl.value - dbl.value) < 1e-4 || @warn "$name: Single and Double values differ" sgl.value dbl.value
        @printf("LP %s, Single %.2f s, Double %.2f s\n", isnan(tL) ? "-" : @sprintf("%.2f s", tL), tS, tD)
        push!(rows, (name = name, h = h, w = w, k = k, R = R, tL = tL, tS = tS, tD = tD,
                     itS = sgl.iter, itD = dbl.iter, value = dbl.value))
    end

    # ---- Table 1 ----
    fmt(v) = isnan(v) ? "-" : @sprintf("%.2f", v)
    lines = [@sprintf("%-2s %-10s %4s %5s %9s %10s %10s %5s %5s %10s │ %8s %8s %8s %6s",
                      "", "grid", "k", "range", "LP (s)", "Single (s)", "Double (s)", "itS", "itD", "value",
                      "paper LP", "paper S", "paper D", "pap.it")]
    for r in rows
        pD, pit, pS, pL = PAPER[r.name]
        push!(lines, @sprintf("%-2s %-10s %4d %5d %9s %10.2f %10.2f %5d %5d %10.3f │ %8s %8.1f %8.1f %6d",
                              r.name, "$(r.h) x $(r.w)", r.k, r.R, fmt(r.tL), r.tS, r.tD, r.itS, r.itD, r.value,
                              isnan(pL) ? "-" : @sprintf("%.1f", pL), pS, pD, pit))
    end
    push!(lines, "Times: mean of $runs run(s) after an untimed warm-up. Paper S is read by eye from Figure 2 (±3 s).")
    table = join(lines, "\n")
    println("\n", table)
    mkpath(joinpath(ROOT, "results"))
    write(joinpath(ROOT, "results", "table1.txt"), table * "\n")

    # ---- Figure 2: yours beside the paper's (log scale, LP included) ----
    names = [r.name for r in rows]
    p1 = log_bars(names, [([r.tL for r in rows], :royalblue, "Direct LP"),
                          ([r.tS for r in rows], :red,       "Single Oracle"),
                          ([r.tD for r in rows], :limegreen, "Double Oracle")];
                  title = "This implementation")
    p2 = log_bars(names, [([PAPER[n][4] for n in names], :royalblue, "Direct LP (Table 1)"),
                          ([PAPER[n][3] for n in names], :red,       "Single Oracle (read by eye)"),
                          ([PAPER[n][1] for n in names], :limegreen, "Double Oracle (Table 1)")];
                  title = "Paper (Table 1 and Figure 2)")
    fig = plot(p1, p2; layout = (1, 2), size = (1400, 550), dpi = 150,
               left_margin = 6Plots.mm, bottom_margin = 6Plots.mm)
    mkpath(joinpath(ROOT, "figures"))
    savefig(fig, joinpath(ROOT, "figures", "figure2.png"))
    println("Saved results/table1.txt and figures/figure2.png")
    return 0
end