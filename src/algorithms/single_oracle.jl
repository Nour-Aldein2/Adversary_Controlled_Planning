# Paper, Sec. 4.1, eq. (6)
# max θ  s.t.  θ ≤ Mq,  1·q = 1,  q ≥ 0


"""
    master_lp(M) -> (value, p, q)

Solve a finite zero-sum matrix game.
The row player minimises cost and the column player maximises it.
"""
function master_lp(M::AbstractMatrix{<:Real})
    n, k = size(M)                                  # number of rows and columns

    # 1. The model, using HiGHS as a solver
    model = Model(HiGHS.Optimizer)
    set_silent(model)

    # 2. Variables
    @variable(model, θ)
    @variable(model, q[1:k] >= 0)

    # 3. Constraints
    @constraint(model, sum(q) == 1)
    @constraint(
        model,
        rows[i in 1:n],
        θ <= sum(M[i, j] * q[j] for j in 1:k)
        )

    # 4. Objective
    @objective(model, Max, θ)

    # 5. Solve, then read answers
    optimize!(model)
    @assert is_solved_and_feasible(model; dual=true)

    p  = max.(-dual.(rows), 0.0)
    q′ = max.(value.(q), 0.0)

    p  ./= sum(p)
    q′ ./= sum(q′)

    return objective_value(model), p, q′
end

"""
    game_matrix(F, adv, J) -> Matrix{Float64}

Restricted game matrix: entry (i, j) is fᵢ ⋅ c_{J[j]}, the cost of path `F[i]`
against sensor `J[j]`.
"""
function game_matrix(F::Vector{<:AbstractVector}, adv::Adversary, J::AbstractVector{<:Integer})
    M = zeros(length(F), length(J))
    for (i, f) in enumerate(F)
        fm = dot(f, adv.m)                  # movement part: the same for every sensor
        fo = adv.O' * f                     # observation part: one entry per sensor
        for (jj, j) in enumerate(J)
            M[i, jj] = fm + fo[j]
        end
    end
    return M
end


# """
#     single_oracle(M; tol = 1e-6, max_iter = 10_000)

# Solve a finite matrix game by repeatedly adding a best-response row.
# All columns are available from the beginning.
# """
# function single_oracle(M::AbstractMatrix{<:Real}; tol = 1e-6, max_iter = 10_000)
#     n, k = size(M)

#     rows = [1]                                 # rows found so far

#     for iter in 1:max_iter
#         # 1. Solve the restricted game eq. (6)
#         θ, p_rows, q = master_lp(M[rows, :])

#         p = zeros(n)
#         p[rows] .= p_rows

#         # 2. Row oracle: find the cheapest row
#         v_l, i = findmin(M * q)

#         v_u = maximum(M' * p)

#         # 3. Check convergence
#         if v_u - v_l <= tol || i in rows    # converged, or nothing new
#             return (
#                 value=(v_l + v_u) / 2,
#                 p=p,
#                 q=q,
#                 rows=rows,
#                 v_l=v_l,
#                 v_u=v_u,
#                 iter=iter
#             )
#         end

#         # 4. Add the new row
#         push!(rows, i)
#     end

#     error("single_oracle did not converge after $max_iter iterations")
# end


"""
    single_oracle(room, adv; tol = 1e-6, max_iter = 1_000, record = false)

Section 4.1: every sensor is in the small game from the start; only the robot's oracle adds paths.
With `record = true` it keeps the same per-iteration history as `double_oracle`.
"""
function single_oracle(room::Room, adv::Adversary; tol = 1e-6, max_iter = 1_000, record = false)
    k   = size(adv.O, 2)
    J   = collect(1:k)                                             # all sensors, always
    row(f) = permutedims(dot(f, adv.m) .+ Vector(adv.O' * f))      # cost of path f against every sensor
    F   = [best_response(room, mixed_cost(adv, fill(1 / k, k)))]   # first path: against a uniform mix
    M   = row(F[1])
    history = []
    for iter in 1:max_iter
        _, p, q = master_lp(M)                                     # small game: paths so far × all sensors
        q   = max.(q, 0.0); q ./= sum(q)
        c   = mixed_cost(adv, q)
        f   = best_response(room, c)                               # robot's oracle
        v_l = dot(f, c)
        f̄   = sum(p .* F)
        j, v_u = best_response(adv, f̄)                            # equals the master LP's value
        record && push!(history, (iter = iter, p = copy(p), q = copy(q), J = J,
                                  f_new = something(findfirst(==(f), F), length(F) + 1),
                                  j_new = j, v_l = v_l, v_u = v_u))
        if v_u - v_l < tol || f in F
            return (value = (v_l + v_u) / 2, p = p, q = q, F = F, J = J,
                    v_l = v_l, v_u = v_u, iter = iter, history = history)
        end
        push!(F, f)
        M = vcat(M, row(f))
    end
    error("single_oracle did not converge after $max_iter iterations")
end

# """
#     single_oracle(room, adv; tol = 1e-6, max_iter = 1_000)

# Single Oracle (paper, Sec. 4.1) on the path-planning game: all sensors from
# the start, paths added one at a time by the robot's oracle R(Cq).
# """
# function single_oracle(room::Room, adv::Adversary; tol = 1e-6, max_iter = 1_000)
#     k = size(adv.O, 2)
#     q = fill(1 / k, k)                                  # "say the uniform distribution"
#     F = [best_response(room, mixed_cost(adv, q))]       # first path

#     for iter in 1:max_iter
#         # 1. Restricted game: the robot may only use paths in F (eq. 6)
#         θ, p, q = master_lp(game_matrix(F, adv, 1:k))

#         # 2. Row oracle: the robot's best path against q
#         c   = mixed_cost(adv, q)
#         f   = best_response(room, c)
#         v_l = dot(f, c)                                 # lower bound
#         v_u = θ                                         # upper bound: robot restricted to F

#         # 3. Converged, or nothing new
#         if v_u - v_l <= tol || f in F
#             return (value = (v_l + v_u) / 2, p = p, q = q, F = F,
#                     v_l = v_l, v_u = v_u, iter = iter)
#         end

#         # 4. Add the new path
#         push!(F, f)
#     end
#     error("single_oracle did not converge after $max_iter iterations")
# end
