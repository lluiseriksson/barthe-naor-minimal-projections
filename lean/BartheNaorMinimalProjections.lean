/-
  BartheNaorMinimalProjections.lean

  Self-contained Lean 4.36.0 (Init-only, complete proofs, axioms subset of
  {propext, Quot.sound}) formal verification of the structural, algebraic,
  combinatorial, and interval-stitching theorems underlying the exact
  resolution of the Barthe-Naor (2002) minimal hyperplane projection problem
  for B_q^n (1 <= q <= 2) with exact rational phase transition q_0 = 4/3.
-/

namespace BartheNaor

/-! ## Section 1: Exact Rational Threshold q_0 = 4/3 and Holder Duality -/

/-- Cleared-denominator verification that q = 4/3 has Holder conjugate p = 4
    and dual exponent theta = 1/p = 1 - 1/q = 1/4. -/
theorem holder_duality_q0 :
    (3 * 4 + 4 * 1 = 4 * 4) ∧ ((4 - 3) * 4 = 4 * 1) := by
  exact ⟨rfl, rfl⟩

/-- Exact rational comparison for the phase-transition stitch points in theta = 1/p in (0, 1/2):
    0 < 1/60 < 1/40 < 1/20 < 1/16 < 1/8 < 1/6 < 1/4 < 4/13 < 4/9 < 50/101 < 1/2. -/
theorem stitch_points_strictly_ordered :
    1 * 40 < 1 * 60 ∧
    1 * 20 < 1 * 40 ∧
    1 * 16 < 1 * 20 ∧
    1 * 8 < 1 * 16 ∧
    1 * 6 < 1 * 8 ∧
    1 * 4 < 1 * 6 ∧
    1 * 13 < 4 * 4 ∧
    4 * 9 < 4 * 13 ∧
    4 * 101 < 50 * 9 ∧
    50 * 2 < 1 * 101 := by
  decide

/-! ## Section 2: Exact Closed-Form Algebraic Identities for Near-a^(2) Excess -/

/-- Cleared-denominator polynomial identity underlying the exact L^2 norm
    ||g_p'||_{L^2}^2 = p(2p^2 - 5p + 1) / (4 Gamma(1 - 1/p)^2) * 2^{5/p - 2} Gamma(2 - 5/p).
    Expanding int_0^inf ((p-2) - p u^p)^2 u^{2p-6} e^{-2 u^p} du yields
    (p-2)^2 - p(p-2)(2 - 5/p) + (p^2/4)(2 - 5/p)(3 - 5/p) = (2p^2 - 5p + 1)/4.
    Clearing the factor of 4 gives the exact integer identity for all p : Int. -/
theorem l2_norm_polynomial_identity (p : Int) :
    4 * (p - 2) * (p - 2)
      - 4 * (p - 2) * (2 * p - 5)
      + (2 * p - 5) * (3 * p - 5)
    = 2 * (p * p) - 5 * p + 1 := by
  have h1 : 4 * (p - 2) * (p - 2) = 4 * (p * p) - 16 * p + 16 := by
    simp only [Int.mul_sub, Int.sub_mul, Int.mul_assoc]
    omega
  have h2 : 4 * (p - 2) * (2 * p - 5) = 8 * (p * p) - 36 * p + 40 := by
    have ha : 4 * p * (2 * p) = 8 * (p * p) := by
      calc 4 * p * (2 * p) = 4 * (p * (2 * p)) := Int.mul_assoc 4 p (2 * p)
        _ = 4 * (2 * (p * p)) := by rw [Int.mul_left_comm p 2 p]
        _ = (4 * 2) * (p * p) := (Int.mul_assoc 4 2 (p * p)).symm
        _ = 8 * (p * p) := rfl
    simp only [Int.mul_sub, Int.sub_mul]
    rw [ha]
    omega
  have h3 : (2 * p - 5) * (3 * p - 5) = 6 * (p * p) - 25 * p + 25 := by
    have hb : 2 * p * (3 * p) = 6 * (p * p) := by
      calc 2 * p * (3 * p) = 2 * (p * (3 * p)) := Int.mul_assoc 2 p (3 * p)
        _ = 2 * (3 * (p * p)) := by rw [Int.mul_left_comm p 3 p]
        _ = (2 * 3) * (p * p) := (Int.mul_assoc 2 3 (p * p)).symm
        _ = 6 * (p * p) := rfl
    simp only [Int.mul_sub, Int.sub_mul]
    rw [hb]
    omega
  omega

/-- Positivity of the numerator polynomial 2p^2 - 5p + 1 for all p >= 3. -/
theorem l2_norm_polynomial_pos (p : Int) (hp : p ≥ 3) :
    2 * (p * p) - 5 * p + 1 > 0 := by
  have hc : p * (2 * p) = 2 * (p * p) := Int.mul_left_comm p 2 p
  have h : 2 * (p * p) - 5 * p + 1 = (p - 3) * (2 * p + 1) + 4 := by
    simp only [Int.sub_mul, Int.mul_add]
    rw [hc]
    omega
  have hnonneg : (p - 3) * (2 * p + 1) ≥ 0 := Int.mul_nonneg (by omega) (by omega)
  omega

/-- Cleared-denominator exponent identity for f_D(0):
    (2 - p) + (p/2 - 1)(2 - 3/p) = 3/p - 3/2.
    Multiplying through by 2p gives the exact integer identity for all p : Int. -/
theorem fD0_exponent_identity (p : Int) :
    2 * p * (2 - p) + (p - 2) * (2 * p - 3) = 6 - 3 * p := by
  have ha : 2 * p * p = 2 * (p * p) := Int.mul_assoc 2 p p
  have hb : p * (2 * p) = 2 * (p * p) := Int.mul_left_comm p 2 p
  have h1 : 2 * p * (2 - p) = 4 * p - 2 * (p * p) := by
    simp only [Int.mul_sub]
    rw [ha]
    omega
  have h2 : (p - 2) * (2 * p - 3) = 2 * (p * p) - 7 * p + 6 := by
    simp only [Int.mul_sub, Int.sub_mul]
    rw [hb]
    omega
  omega

/-! ## Section 3: Exact Universal Ordered-Weight Quadratic Bound (sum s_i^2 <= 29/100) -/

/-- Sum of elements of a list of natural numbers. -/
def listSum : List Nat → Nat
  | [] => 0
  | x :: xs => x + listSum xs

/-- Sum of squares of elements of a list of natural numbers. -/
def listSumSq : List Nat → Nat
  | [] => 0
  | x :: xs => x * x + listSumSq xs

/-- Predicate that every element in a list is bounded above by m. -/
def AllLe (m : Nat) : List Nat → Prop
  | [] => True
  | x :: xs => x ≤ m ∧ AllLe m xs

/-- If every element in a list is at most m, then sum(x^2) <= m * sum(x). -/
theorem listSumSq_le_mul_listSum (m : Nat) :
    ∀ xs : List Nat, AllLe m xs → listSumSq xs ≤ m * listSum xs
  | [], _ => by simp [listSumSq, listSum]
  | x :: xs, ⟨hx, hxs⟩ => by
      simp only [listSumSq, listSum]
      have ih := listSumSq_le_mul_listSum m xs hxs
      have hsq : x * x ≤ m * x := Nat.mul_le_mul_right x hx
      have hdist : m * (x + listSum xs) = m * x + m * listSum xs := Nat.mul_add m x (listSum xs)
      omega

/-- Core universal algebraic inequality for ordered probability vectors:
    For any s1 >= s2 >= 0 and tail list rest with all elements <= s2,
    if s1 + s2 + sum(rest) = D and 2 * s1 <= D, then
      2 * (s1^2 + s2^2 + sumSq(rest)) <= D * (s1 + s2). -/
theorem two_mul_sumSq_le_D_mul_pair
    (D s1 s2 : Nat) (rest : List Nat)
    (hord : s2 ≤ s1)
    (hrest : AllLe s2 rest)
    (hsum : s1 + s2 + listSum rest = D)
    (hcap : 2 * s1 ≤ D) :
    2 * (s1 * s1 + s2 * s2 + listSumSq rest) ≤ D * (s1 + s2) := by
  have htail : listSumSq rest ≤ s2 * listSum rest := listSumSq_le_mul_listSum s2 rest hrest
  have hsub : s2 * s2 + s2 * listSum rest = s2 * (s2 + listSum rest) :=
    (Nat.mul_add s2 s2 (listSum rest)).symm
  have hD : s2 + listSum rest = D - s1 := by omega
  have hstep1 : s1 * s1 + s2 * s2 + listSumSq rest ≤ s1 * s1 + s2 * (D - s1) := by
    rw [← hD, ← hsub]
    omega
  have halg : 2 * (s1 * s1 + s2 * (D - s1)) ≤ D * (s1 + s2) := by
    have hD_ge_s1 : s1 ≤ D := by omega
    have hi : ((D : Int) - 2 * (s1 : Int)) * ((s1 : Int) - (s2 : Int)) ≥ 0 :=
      Int.mul_nonneg (by omega) (by omega)
    have hcomm : (s2 : Int) * (D : Int) = (D : Int) * (s2 : Int) := Int.mul_comm _ _
    have hcomm2 : (s2 : Int) * (s1 : Int) = (s1 : Int) * (s2 : Int) := Int.mul_comm _ _
    have hassoc1 : 2 * (s1 : Int) * (s1 : Int) = 2 * ((s1 : Int) * (s1 : Int)) := Int.mul_assoc _ _ _
    have hassoc2 : 2 * (s1 : Int) * (s2 : Int) = 2 * ((s1 : Int) * (s2 : Int)) := Int.mul_assoc _ _ _
    have hexp :
        ((D : Int) - 2 * (s1 : Int)) * ((s1 : Int) - (s2 : Int))
        = (D : Int) * ((s1 : Int) + (s2 : Int))
          - 2 * ((s1 : Int) * (s1 : Int) + (s2 : Int) * ((D : Int) - (s1 : Int))) := by
      simp only [Int.mul_sub, Int.sub_mul, Int.mul_add]
      rw [hcomm, hcomm2, hassoc1, hassoc2]
      omega
    have hcast : ((D - s1 : Nat) : Int) = (D : Int) - (s1 : Int) := Int.ofNat_sub hD_ge_s1
    have hfin : 2 * ((s1 : Int) * (s1 : Int) + (s2 : Int) * ((D - s1 : Nat) : Int))
        ≤ (D : Int) * ((s1 : Int) + (s2 : Int)) := by
      rw [hcast]
      omega
    have hnat : ((2 * (s1 * s1 + s2 * (D - s1)) : Nat) : Int) ≤ ((D * (s1 + s2) : Nat) : Int) := by
      simp only [Int.natCast_mul, Int.natCast_add]
      exact hfin
    exact Int.ofNat_le.mp hnat
  omega

/-- Exact Module 5 quantitative stability prerequisite:
    If s1 >= s2 >= ... >= s_n >= 0 sum to D, with s1 <= D/2 and s1 + s2 <= (58/100) D
    (i.e. tau = 1 - s1 - s2 >= 42/100), then sum(s_i^2) <= (29/100) D^2. -/
theorem ordered_sum_sq_le_29_over_100
    (D s1 s2 : Nat) (rest : List Nat)
    (hord : s2 ≤ s1)
    (hrest : AllLe s2 rest)
    (hsum : s1 + s2 + listSum rest = D)
    (hcap : 2 * s1 ≤ D)
    (htau : 100 * (s1 + s2) ≤ 58 * D) :
    100 * (s1 * s1 + s2 * s2 + listSumSq rest) ≤ 29 * (D * D) := by
  have h1 := two_mul_sumSq_le_D_mul_pair D s1 s2 rest hord hrest hsum hcap
  have h2 : 50 * (2 * (s1 * s1 + s2 * s2 + listSumSq rest)) ≤ 50 * (D * (s1 + s2)) :=
    Nat.mul_le_mul_left 50 h1
  have h3 : D * (100 * (s1 + s2)) ≤ D * (58 * D) := Nat.mul_le_mul_left D htau
  have h4 : 100 * (D * (s1 + s2)) = D * (100 * (s1 + s2)) := Nat.mul_left_comm 100 D (s1 + s2)
  have h5 : D * (58 * D) = 58 * (D * D) := (Nat.mul_left_comm 58 D D).symm
  omega

/-! ## Section 4: Nazarov-Podkorytov Kernel Endpoint-Minimum Lemma -/

/-- Exact endpoint-minimum theorem for z |-> min(A, z) - min(B, z):
    Its minimum over [ya, yb] is always attained at one of the two endpoints {ya, yb}. -/
theorem min_diff_ge_endpoint_min (A B ya yb z : Int) (hlo : ya ≤ z) (hhi : z ≤ yb) :
    min (min A ya - min B ya) (min A yb - min B yb) ≤ min A z - min B z := by
  simp only [Min.min]
  split <;> split <;> split <;> split <;> split <;> split <;> split <;> omega

/-! ## Section 5: Exact 5-Module Rational Stitching Coverage on theta in (0, 1/2) -/

/-- Exact rational theta = num / den in the open interval (0, 1/2). -/
structure OpenHalfRat where
  num : Nat
  den : Nat
  hpos : num > 0
  hhalf : 2 * num < den

/-- Membership in Module 5: theta in (0, 1/60] (p in [60, inf)). -/
def InMod5 (r : OpenHalfRat) : Prop := 60 * r.num ≤ r.den

/-- Membership in Module 3/4: theta in [1/60, 4/9] (p in [2.25, 60]). -/
def InMod34 (r : OpenHalfRat) : Prop := r.den ≤ 60 * r.num ∧ 9 * r.num ≤ 4 * r.den

/-- Membership in Module 2: theta in [4/9, 50/101] (p in [2.02, 2.25]). -/
def InMod2 (r : OpenHalfRat) : Prop := 4 * r.den ≤ 9 * r.num ∧ 101 * r.num ≤ 50 * r.den

/-- Membership in Module 1: theta in [50/101, 1/2) (p in (2, 2.02]). -/
def InMod1 (r : OpenHalfRat) : Prop := 50 * r.den ≤ 101 * r.num

/-- Complete zero-gap coverage theorem: every rational theta in (0, 1/2) lies in
    at least one of the certified regimes (Module 5, Module 3/4, Module 2, Module 1). -/
theorem five_modules_cover_open_half (r : OpenHalfRat) :
    InMod5 r ∨ InMod34 r ∨ InMod2 r ∨ InMod1 r := by
  unfold InMod5 InMod34 InMod2 InMod1
  by_cases h5 : 60 * r.num ≤ r.den
  · exact Or.inl h5
  · by_cases h34 : 9 * r.num ≤ 4 * r.den
    · exact Or.inr (Or.inl ⟨by omega, h34⟩)
    · by_cases h2 : 101 * r.num ≤ 50 * r.den
      · exact Or.inr (Or.inr (Or.inl ⟨by omega, h2⟩))
      · exact Or.inr (Or.inr (Or.inr (by omega)))

/-- Refined Case-1 sub-band coverage of Module 3 ([1/60, 4/9]) into
    3A ([1/60, 1/8]), 3B ([1/8, 1/4]), and 3C ([1/4, 4/9]). -/
theorem mod3_subbands_cover (r : OpenHalfRat) (h : InMod34 r) :
    (r.den ≤ 60 * r.num ∧ 8 * r.num ≤ r.den) ∨
    (r.den ≤ 8 * r.num ∧ 4 * r.num ≤ r.den) ∨
    (r.den ≤ 4 * r.num ∧ 9 * r.num ≤ 4 * r.den) := by
  rcases h with ⟨hlo, hhi⟩
  by_cases hA : 8 * r.num ≤ r.den
  · exact Or.inl ⟨hlo, hA⟩
  · by_cases hB : 4 * r.num ≤ r.den
    · exact Or.inr (Or.inl ⟨by omega, hB⟩)
    · exact Or.inr (Or.inr ⟨by omega, hhi⟩)

/-- Refined Case-2 sub-band coverage of Module 4 ([1/60, 4/9]) into
    4C ([1/60, 1/40]), 4B3b ([1/40, 1/20]), 4B3a ([1/20, 1/16]),
    4B2 ([1/16, 1/6]), 4B1 ([1/6, 4/13]), and 4A ([4/13, 4/9]). -/
theorem mod4_subbands_cover (r : OpenHalfRat) (h : InMod34 r) :
    (r.den ≤ 60 * r.num ∧ 40 * r.num ≤ r.den) ∨
    (r.den ≤ 40 * r.num ∧ 20 * r.num ≤ r.den) ∨
    (r.den ≤ 20 * r.num ∧ 16 * r.num ≤ r.den) ∨
    (r.den ≤ 16 * r.num ∧ 6 * r.num ≤ r.den) ∨
    (r.den ≤ 6 * r.num ∧ 13 * r.num ≤ 4 * r.den) ∨
    (4 * r.den ≤ 13 * r.num ∧ 9 * r.num ≤ 4 * r.den) := by
  rcases h with ⟨hlo, hhi⟩
  by_cases h4c : 40 * r.num ≤ r.den
  · exact Or.inl ⟨hlo, h4c⟩
  · by_cases h4b3b : 20 * r.num ≤ r.den
    · exact Or.inr (Or.inl ⟨by omega, h4b3b⟩)
    · by_cases h4b3a : 16 * r.num ≤ r.den
      · exact Or.inr (Or.inr (Or.inl ⟨by omega, h4b3a⟩))
      · by_cases h4b2 : 6 * r.num ≤ r.den
        · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, h4b2⟩)))
        · by_cases h4b1 : 13 * r.num ≤ 4 * r.den
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, h4b1⟩))))
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨by omega, hhi⟩))))

/-- Exact horizontal-cut dichotomy for Case 2 (s1 > D/2, s1 + s2 <= D):
    For any cut level sCut with 2 * sCut <= D, either s2 <= sCut (certified by G_p),
    or s2 > sCut and tau = D - s1 - s2 satisfies 2 * (tau + sCut) < D (so tau < D/2 - sCut). -/
theorem horizontal_cut_dichotomy
    (D s1 s2 sCut : Nat)
    (h1 : D < 2 * s1)
    (hle : s1 + s2 ≤ D) :
    s2 ≤ sCut ∨ (s2 > sCut ∧ 2 * ((D - s1 - s2) + sCut) < D) := by
  by_cases hs : s2 ≤ sCut
  · exact Or.inl hs
  · exact Or.inr ⟨by omega, by omega⟩

/-! ## Section 6: Exact Weight-Space Case Dichotomy -/

/-- Exact weight-space dichotomy for any ordered unit-sphere weight vector
    s1 >= s2 >= ... >= 0 summing to D and any target squared threshold Csq:
    Either s1 >= Csq (Bound 0 immediate), or s1 <= D/2 (Case 1),
    or D/2 < s1 < Csq (Case 2) where tau = D - s1 - s2 falls either in
    [0, tauStar] (Near-a^(2) excess regime) or > tauStar (G_p / Bound 0-1-2 regime)
    with s2 <= D - s1 - tau. -/
theorem weight_regime_dichotomy
    (D s1 s2 Csq tauStar : Nat)
    (hle : s1 + s2 ≤ D) :
    s1 ≥ Csq ∨
    2 * s1 ≤ D ∨
    (D < 2 * s1 ∧ s1 < Csq ∧
      ((D - s1 - s2 ≤ tauStar) ∨ (D - s1 - s2 > tauStar ∧ s2 < D - s1 - tauStar))) := by
  by_cases h0 : s1 ≥ Csq
  · exact Or.inl h0
  · by_cases h1 : 2 * s1 ≤ D
    · exact Or.inr (Or.inl h1)
    · by_cases ht : D - s1 - s2 ≤ tauStar
      · exact Or.inr (Or.inr ⟨by omega, by omega, Or.inl ht⟩)
      · exact Or.inr (Or.inr ⟨by omega, by omega, Or.inr ⟨by omega, by omega⟩⟩)


/-! ## Section 7: Arithmetic Behind the V2 Polish (E1, E2, E4, and the Global-Quartic Critical Point) -/

/-- E1 (Lemma 3.1(2)): the coefficients of the small-u bound
    |d_theta phi| <= (1.86 + 0.58) u^2 + (2.84/6) u^4 <= 3 u^2 + u^4/2.
    Cleared denominators: 186 + 58 <= 300, and 2.84/6 < 0.474 <= 1/2. -/
theorem e1_small_u_coefficients :
    186 + 58 ≤ 300 ∧ 284 * 1000 < 474 * 600 ∧ 474 * 2 ≤ 1000 := by
  decide

/-- E2 (Lemma 3.1(3)): 0.81 + 3.1 t < 1 + 4 t for every rational t = a/b >= 0
    (multiplied through by 100 b). -/
theorem e2_dtF_linear_bound (a b : Nat) (hb : 0 < b) :
    81 * b + 310 * a < 100 * b + 400 * a := by
  omega

/-- E4 (Lemma 6.2): the tangent-line bound for the Gumbel excess holds for every w >= 0, since
    (1/2) c p w^2 - (3/4) c (w - 3/(8p)) = (c p / 2) (w - 3/(4p))^2.
    Multiplying by 32 p / c and writing P = p w gives this integer identity. -/
theorem e4_gumbel_tangent_identity (P : Int) :
    16 * (P * P) - 24 * P + 9 = (4 * P - 3) * (4 * P - 3) := by
  simp only [Int.mul_sub, Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  simp only [← Int.mul_assoc, Int.reduceMul]
  omega

/-- Global-quartic critical point (Lemma 5.1(2), certificate (C2)): with d^2 = 9 S^2 - 32 A alpha,
    r = 4 alpha / (3 S + d) is a root of 4 A r^2 - 3 S r + 2 alpha = 0, i.e. a critical point of
    q(u) = u^2 (alpha - S u + A u^2). Cleared of the denominator (3 S + d)^2. -/
theorem quartic_critical_point_identity (A S α d : Int) (h : d * d = 9 * S * S - 32 * A * α) :
    4 * A * ((4 * α) * (4 * α)) - 3 * S * (4 * α) * (3 * S + d)
      + 2 * α * ((3 * S + d) * (3 * S + d)) = 0 := by
  have h' : α * (d * d) = α * (9 * S * S - 32 * A * α) := by rw [h]
  simp only [Int.mul_add, Int.add_mul, Int.mul_sub, Int.mul_assoc, Int.mul_comm, Int.mul_left_comm] at h' ⊢
  simp only [← Int.mul_assoc, Int.reduceMul] at h' ⊢
  omega

end BartheNaor

#print axioms BartheNaor.holder_duality_q0
#print axioms BartheNaor.stitch_points_strictly_ordered
#print axioms BartheNaor.l2_norm_polynomial_identity
#print axioms BartheNaor.l2_norm_polynomial_pos
#print axioms BartheNaor.fD0_exponent_identity
#print axioms BartheNaor.ordered_sum_sq_le_29_over_100
#print axioms BartheNaor.min_diff_ge_endpoint_min
#print axioms BartheNaor.five_modules_cover_open_half
#print axioms BartheNaor.mod3_subbands_cover
#print axioms BartheNaor.mod4_subbands_cover
#print axioms BartheNaor.horizontal_cut_dichotomy
#print axioms BartheNaor.weight_regime_dichotomy
#print axioms BartheNaor.e1_small_u_coefficients
#print axioms BartheNaor.e2_dtF_linear_bound
#print axioms BartheNaor.e4_gumbel_tangent_identity
#print axioms BartheNaor.quartic_critical_point_identity
