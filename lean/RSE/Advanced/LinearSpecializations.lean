import RSE.Advanced.LinearChannels
import RSE.Advanced.GraphDifferenceWorld

namespace RSE.Advanced

noncomputable section

variable {F V : Type*} [Field F]

abbrev GraphSlot (H : Fin n → Finset V) := Σ j, {v // v ∈ H j}
abbrev GraphEdge (H : Fin n → Finset V) := Σ j, ({v // v ∈ H j} × {v // v ∈ H j})

def graphWorldMap (F : Type*) [Field F] (H : Fin n → Finset V) :
    (V → F) →ₗ[F] (GraphSlot H → F) := LinearMap.pi fun i => LinearMap.proj i.2.val

def graphMaskMap (F : Type*) [Field F] (H : Fin n → Finset V) :
    (Fin n → F) →ₗ[F] (GraphSlot H → F) := LinearMap.pi fun i => LinearMap.proj i.1

/-- Oriented differences on all co-observed pairs, with one row per pair and document. -/
def graphIncidence (F : Type*) [Field F] (H : Fin n → Finset V) :
    (V → F) →ₗ[F] (GraphEdge H → F) :=
  LinearMap.pi fun e =>
    LinearMap.proj (R := F) (φ := fun _ : V => F) e.2.1.val -
      LinearMap.proj (R := F) (φ := fun _ : V => F) e.2.2.val

theorem graph_incidence_kernel_iff (H : Fin n → Finset V) (θ : V → F) :
    θ ∈ LinearMap.ker (graphIncidence F H) ↔
      ∀ u v, (graphComponents H).r u v → θ u = θ v := by
  rw [LinearMap.mem_ker]
  constructor
  · intro h u v hc
    induction hc with
    | rel u v hr =>
      obtain ⟨j,hu,hv⟩ := hr
      exact sub_eq_zero.mp (congrFun h ⟨j,⟨⟨u,hu⟩,⟨v,hv⟩⟩⟩)
    | refl => rfl
    | symm _ _ _ ih => exact ih.symm
    | trans _ _ _ _ _ ih₁ ih₂ => exact ih₁.trans ih₂
  · intro h
    funext e
    change θ e.2.1.val - θ e.2.2.val = 0
    exact sub_eq_zero.mpr (h _ _ (.rel _ _ ⟨e.1,e.2.1.property,e.2.2.property⟩))

/-- Pulling a component value back to its vertices gives the full incidence kernel. -/
def graph_incidence_kernel_equiv (H : Fin n → Finset V) :
    (Quotient (graphComponents H) → F) ≃ₗ[F] LinearMap.ker (graphIncidence F H) where
  toFun z := ⟨fun v => z (component (graphComponents H) v),
    (graph_incidence_kernel_iff H _).mpr (fun _ _ h => congrArg z (Quotient.sound h))⟩
  invFun x := Quotient.lift x.val ((graph_incidence_kernel_iff H _).mp x.property)
  left_inv z := by
    funext q
    induction q using Quotient.inductionOn with
    | _ x => rfl
  right_inv _ := rfl
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

theorem graph_incidence_rank [Fintype V] (H : Fin n → Finset V) :
    Module.finrank F (LinearMap.range (graphIncidence F H)) =
      Fintype.card V - Nat.card (Quotient (graphComponents H)) := by
  classical
  letI : Fintype (Quotient (graphComponents H)) := Fintype.ofFinite _
  have hk := (graph_incidence_kernel_equiv (F := F) H).finrank_eq
  rw [Module.finrank_pi] at hk
  have hr := LinearMap.finrank_range_add_finrank_ker (graphIncidence F H)
  rw [Module.finrank_pi,← hk] at hr
  rw [Nat.card_eq_fintype_card]
  omega

theorem graph_observation_linear_specialization [DecidableEq V] (H : Fin n → Finset V)
    (θ φ : V → F) (x y : Fin n → F) :
    differenceObserved H θ x = differenceObserved H φ y ↔
      maskedLinear (graphWorldMap F H) (graphMaskMap F H) θ x =
        maskedLinear (graphWorldMap F H) (graphMaskMap F H) φ y := by
  constructor
  · intro h
    funext v
    simpa [differenceObserved,v.2.property] using congrFun (congrFun h v.1) v.2.val
  · intro h
    funext j v
    by_cases hv : v ∈ H j
    · simp only [differenceObserved,hv,if_true,Option.some.injEq]
      exact congrFun h ⟨j,⟨v,hv⟩⟩
    · simp [differenceObserved,hv]

theorem graph_channel_incidence_kernel [DecidableEq V] (H : Fin n → Finset V) :
    LinearMap.ker (quotientChannel (graphWorldMap F H) (graphMaskMap F H)) =
      LinearMap.ker (graphIncidence F H) := by
  ext θ
  rw [graph_incidence_kernel_iff,LinearMap.mem_ker,← map_zero
    (quotientChannel (graphWorldMap F H) (graphMaskMap F H)),quotient_observation_sufficient]
  simp_rw [← graph_observation_linear_specialization]
  constructor
  · intro h
    obtain ⟨x,hx⟩ := h 0
    have he := difference_graph_supported H θ 0 0 x hx
    exact fun u v huv => sub_eq_zero.mp (by simpa [difference] using he u v huv)
  · intro h x
    have he : SameDifferences (graphComponents H) θ 0 := by
      intro u v huv
      simp [difference,h u v huv]
    exact ⟨graphReindex H θ 0 x,difference_reindex H θ 0 he x⟩

theorem graph_quotient_exact [DecidableEq V] (H : Fin n → Finset V) (θ φ : V → F) :
    quotientChannel (graphWorldMap F H) (graphMaskMap F H) θ =
      quotientChannel (graphWorldMap F H) (graphMaskMap F H) φ ↔
        graphIncidence F H θ = graphIncidence F H φ := by
  rw [← sub_eq_zero,← map_sub,← LinearMap.mem_ker,graph_channel_incidence_kernel,
    LinearMap.mem_ker,map_sub,sub_eq_zero]

theorem graph_quotient_rank [Fintype V] [DecidableEq V] (H : Fin n → Finset V) :
    Module.finrank F (LinearMap.range (quotientChannel (graphWorldMap F H) (graphMaskMap F H))) =
      Fintype.card V - Nat.card (Quotient (graphComponents H)) := by
  have he := LinearMap.finrank_range_add_finrank_ker
    (quotientChannel (graphWorldMap F H) (graphMaskMap F H))
  rw [graph_channel_incidence_kernel] at he
  have hi := LinearMap.finrank_range_add_finrank_ker (graphIncidence F H)
  rw [graph_incidence_rank] at hi
  omega

abbrev PairSlot (e : Exposure n d) :=
  {i : Fin n × Fin d × Bool // (if i.2.2 then (e i.1 i.2.1).2 else (e i.1 i.2.1).1) = true}

def pairWorldMap (F : Type*) [Field F] (e : Exposure n d) :
    (Fin d → F) →ₗ[F] (PairSlot e → F) :=
  LinearMap.pi fun i => if i.val.2.2 then LinearMap.proj i.val.2.1 else 0

def pairMaskMap (F : Type*) [Field F] (e : Exposure n d) :
    Masks n d F →ₗ[F] (PairSlot e → F) :=
  LinearMap.pi fun i =>
    (LinearMap.proj (R := F) (φ := fun _ : Fin d => F) i.val.2.1).comp
      (LinearMap.proj (R := F) (φ := fun _ : Fin n => Fin d → F) i.val.1)

theorem pair_channel_linear_specialization (e : Exposure n d)
    (θ φ : Fin d → F) (x y : Masks n d F) :
    observed e θ x = observed e φ y ↔
      maskedLinear (pairWorldMap F e) (pairMaskMap F e) θ x =
        maskedLinear (pairWorldMap F e) (pairMaskMap F e) φ y := by
  constructor
  · intro h
    funext u
    rcases u with ⟨⟨j,i,b⟩,hb⟩
    have he := congrFun (congrFun h j) i
    cases b
    · simp only [Bool.false_eq_true,if_false] at hb
      simpa [maskedLinear,pairWorldMap,pairMaskMap,observed,hb] using congrArg Prod.fst he
    · simp only [if_true] at hb
      simpa [maskedLinear,pairWorldMap,pairMaskMap,observed,hb,add_comm] using congrArg Prod.snd he
  · intro h
    funext j i
    apply Prod.ext
    · by_cases hj : (e j i).1 = true
      · have he := congrFun h ⟨(j,i,false),hj⟩
        simpa [maskedLinear,pairWorldMap,pairMaskMap,observed,hj] using he
      · simp [observed,hj]
    · by_cases hj : (e j i).2 = true
      · have he := congrFun h ⟨(j,i,true),hj⟩
        simpa [maskedLinear,pairWorldMap,pairMaskMap,observed,hj,add_comm] using he
      · simp [observed,hj]

theorem pair_quotient_exact (e : Exposure n d) (θ φ : Fin d → F) :
    quotientChannel (pairWorldMap F e) (pairMaskMap F e) θ =
      quotientChannel (pairWorldMap F e) (pairMaskMap F e) φ ↔ Compatible (revealed e) θ φ := by
  rw [quotient_observation_sufficient]
  simp_rw [← pair_channel_linear_specialization]
  exact ⟨fun he => by obtain ⟨y,hy⟩ := he 0; exact equal_observations_compatible e θ φ 0 y hy,
    fun hc x => ⟨reindexMasks e θ φ x,observed_reindex e θ φ hc x⟩⟩

theorem pair_quotient_rank (e : Exposure n d) :
    Module.finrank F (LinearMap.range (quotientChannel (pairWorldMap F e) (pairMaskMap F e))) =
      (revealed e).card := by
  classical
  let H := quotientChannel (pairWorldMap F e) (pairMaskMap F e)
  have he (θ : Fin d → F) : θ ∈ LinearMap.ker H ↔ Compatible (revealed e) θ 0 := by
    rw [LinearMap.mem_ker,← map_zero H]
    exact pair_quotient_exact e θ 0
  let E : LinearMap.ker H ≃ₗ[F] ({i : Fin d // i ∉ revealed e} → F) :=
    { toEquiv := (Equiv.subtypeEquivRight he).trans (unknown_coordinates_uniform (revealed e) 0)
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }
  have hk := E.finrank_eq
  rw [Module.finrank_pi,Fintype.card_subtype_compl,Fintype.card_fin,Fintype.card_coe] at hk
  have hr := LinearMap.finrank_range_add_finrank_ker H
  rw [Module.finrank_pi,Fintype.card_fin,hk] at hr
  have hb := Finset.card_le_univ (revealed e)
  rw [Fintype.card_fin] at hb
  change Module.finrank F (LinearMap.range H) = _
  omega

end
end RSE.Advanced
