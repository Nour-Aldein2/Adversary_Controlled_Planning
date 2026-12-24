# # Paper, Sec. 4.2: both players' strategy sets grow, each by its own oracle.
# # "We initialize R̄ with an arbitrary row, and C̄ with an arbitrary column."

# """
#     double_oracle(room, adv; tol = 1e-6, max_iter = 1_000)

# Double Oracle (paper, Sec. 4.2): paths `F` grow by the robot's oracle R(q), and
# sensors `J` by the adversary's oracle C(p), until the bounds v_l and v_u meet.
# """
# function double_oracle(room::Room, adv::Adversary; tol = 1e-6, max_iter = 1_000)
#     k = size(adv.O, 2)
#     J = [1]                                             # an arbitrary column
#     F = [best_response(room, pure_cost(adv, 1))]        # an arbitrary row

#     for iter in 1:max_iter
#         # 1. Restricted game: paths in F against sensors in J
#         _, p, qJ = master_lp(game_matrix(F, adv, J))
#         q = zeros(k)
#         q[J] .= qJ                                      # spread over all k sensors

#         # 2. Row oracle R(q): the robot's best path → lower bound
#         c   = mixed_cost(adv, q)
#         f   = best_response(room, c)
#         v_l = dot(f, c)

#         # 3. Column oracle C(p): the adversary's best sensor → upper bound
#         f̄      = sum(p .* F)
#         j, v_u = best_response(adv, f̄)

#         # 4. Converged ("vu − vℓ < ε"), or nothing new to add
#         if v_u - v_l < tol || (f in F && j in J)
#             return (value = (v_l + v_u) / 2, p = p, q = q, F = F, J = J,
#                     v_l = v_l, v_u = v_u, iter = iter)
#         end

#         # 5. Add whatever is new
#         f in F || push!(F, f)
#         j in J || push!(J, j)
#     end
#     error("double_oracle did not converge after $max_iter iterations")
# end


# Paper, Sec. 4.2: both players' strategy sets grow, each by its own oracle.
# "We initialize R̄ with an arbitrary row, and C̄ with an arbitrary column."

"""
    double_oracle(room, adv; tol = 1e-6, max_iter = 1_000, record = false)

Section 4.2: both players' oracles add strategies to a small game F × J. The cost table M
grows by one row (new path) and/or one column (new sensor) per iteration, instead of being
rebuilt from scratch. With `record = true` it keeps a per-iteration history for plotting.
"""
function double_oracle(room::Room, adv::Adversary; tol = 1e-6, max_iter = 1_000, record = false)
    k = size(adv.O, 2)
    J = [1]
    F = [best_response(room, pure_cost(adv, 1))]
    M = game_matrix(F, adv, J)                                     # 1 × 1 to start
    history = []
    for iter in 1:max_iter
        _, p, qJ = master_lp(M)
        q = zeros(k); q[J] .= qJ
        c   = mixed_cost(adv, q)
        f   = best_response(room, c)                               # robot's oracle
        v_l = dot(f, c)
        f̄   = sum(p .* F)
        j, v_u = best_response(adv, f̄)                            # adversary's oracle
        record && push!(history, (iter = iter, p = copy(p), q = copy(q), J = copy(J),
                                  f_new = something(findfirst(==(f), F), length(F) + 1),
                                  j_new = j, v_l = v_l, v_u = v_u))
        if v_u - v_l < tol || (f in F && j in J)
            return (value = (v_l + v_u) / 2, p = p, q = q, F = F, J = J,
                    v_l = v_l, v_u = v_u, iter = iter, history = history)
        end
        if !(f in F)                                               # new row: path f vs sensors in J
            push!(F, f)
            M = vcat(M, permutedims(dot(f, adv.m) .+ Vector(adv.O' * f)[J]))
        end
        if !(j in J)                                               # new column: sensor j vs every path
            push!(J, j)
            M = hcat(M, [dot(fi, adv.m) + dot(adv.O[:, j], fi) for fi in F])
        end
    end
    error("double_oracle did not converge after $max_iter iterations")
end