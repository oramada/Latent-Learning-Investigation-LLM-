import RSE.Serialization

namespace RSE.Fixtures

-- Transcribed from the two published numeric examples. This is a partial
-- vocabulary because the frozen configuration archive was unavailable.
def vocabulary : List (String × Nat) :=
  [("The",6), ("article",11), ("axle",13), ("axle.",14), ("blooded",15),
   ("definite",24), ("dog",25), ("force",27), ("generates",28), ("mammal",31),
   ("movement",34), ("muscle",35), ("ramp",43), ("shaft",48), ("the",51),
   ("tissue",52), ("using",54), ("vertebrate",56), ("walk",57), ("walks.",58),
   ("warm",59), ("rotating",60), ("with",61)]

def tokenId : Token → Option Nat
  | .eos => some 0
  | .startRecord => some 1
  | .definition => some 2
  | .links => some 3
  | .separator => some 4
  | .endRecord => some 5
  | .word word => (vocabulary.find? (fun p => p.1 == word)).map Prod.snd

def sourceWords (source : String) : List String :=
  (source.splitOn " ").filter (· != "")

def bank : Bank
  | "the" => some ⟨"the", ["definite", "article"], []⟩
  | "dog" => some ⟨"dog", ["mammal", "with", "muscle"], ["mammal", "muscle"]⟩
  | "walk" => some ⟨"walk", ["movement", "using", "muscle"], ["movement", "muscle"]⟩
  | "mammal" => some ⟨"mammal", ["warm", "blooded", "vertebrate"], []⟩
  | "muscle" => some ⟨"muscle", ["tissue", "generates", "force"], ["force"]⟩
  | "movement" => some ⟨"movement", ["change", "of", "position"], []⟩
  | "force" => some ⟨"force", ["push", "or", "pull"], []⟩
  | "axle" => some ⟨"axle", ["rotating", "shaft"], []⟩
  -- Only the encoded length of the omitted ramp is specified in the paper.
  | "ramp" => some ⟨"ramp", List.replicate 8 "article", []⟩
  | _ => none

def resolve (source : String) : List Sense :=
  (sourceWords source).filterMap fun word =>
    match word with
    | "The" => some "the"
    | "dog" => some "dog"
    | "walks." => some "walk"
    | "ramp" => some "ramp"
    | "axle." => some "axle"
    | _ => none

def config : Config := ⟨bank, resolve, fun s => (sourceWords s).map .word, 128⟩

def encodeIds (c : Config) (source : String) (depth budget : Nat) (order : Order) :
    Option (List Nat) := do
  let tokens ← rse c source depth budget order
  tokens.mapM tokenId

def dogSource := "The dog walks."
def rampSource := "The ramp axle."

def articleBlock : List Nat := [1, 51, 2, 24, 11, 3, 5]
def dogBlock : List Nat := [1,25,2,31,61,35,3,31,4,35,5]
def mammalBlock : List Nat := [1,31,2,59,15,56,3,5]
def muscleBlock : List Nat := [1,35,2,52,28,27,3,27,5]
def walkBlock : List Nat := [1,57,2,34,54,35,3,34,4,35,5]

def check (name : String) (passed : Bool) : IO Unit :=
  if passed then IO.println ("PASS " ++ name)
  else throw (IO.userError ("FAIL " ++ name))

#eval check "dog_tree_ids" (decide (encodeIds config dogSource 2 46 .tree = some
      [6,25,58,1,51,2,24,11,3,5,1,25,2,31,61,35,3,31,4,35,5,
       1,31,2,59,15,56,3,5,1,35,2,52,28,27,3,27,5,
       1,57,2,34,54,35,3,34,4,35,5,0]))

#eval check "dog_level_ids" (decide (encodeIds config dogSource 2 46 .level =
      some ([6,25,58] ++ articleBlock ++ dogBlock ++ walkBlock ++ mammalBlock ++ muscleBlock ++ [0])))

#eval check "dog_canonical_ids" (decide (encodeIds config dogSource 2 46 .canonical =
      some ([6,25,58] ++ dogBlock ++ mammalBlock ++ muscleBlock ++ articleBlock ++ walkBlock ++ [0])))

#eval check "dog_selection" (decide (let s := select bank (resolve dogSource) 2 46
    visited s = ["the","dog","walk","mammal","muscle"] ∧ s.remaining = 0 ∧ cost s = 46 ∧
      s.events.map (·.decision) =
        [.accepted,.accepted,.accepted,.accepted,.accepted,.overBudget,.duplicate]))

#eval check "ramp_skip_ids" (decide (encodeIds config rampSource 2 14 .tree =
      some [6,43,14,1,51,2,24,11,3,5,1,13,2,60,48,3,5,0]))

#eval check "zero_depth_ids" (decide (encodeIds config dogSource 0 46 .tree = some [6,25,58,0]))

#eval check "context_cap_ids" (decide (encodeIds { config with contextLimit := 11 } dogSource 2 46 .tree =
      some ([6,25,58] ++ articleBlock ++ [0])))

#eval check "source_too_long" (decide (encodeIds { config with contextLimit := 3 } dogSource 0 46 .tree = none))

#eval check "unknown_source_word" (decide (encodeIds config "unknown" 0 46 .tree = none))

def cyclicBank : Bank
  | "a" => some ⟨"a", [], ["missing", "b", "b"]⟩
  | "b" => some ⟨"b", [], ["a"]⟩
  | _ => none

theorem cycle_duplicate_missing :
    let s := select cyclicBank ["a"] 5 100
    visited s = ["a", "b"] ∧ s.events.map (·.decision) =
      [.accepted, .missing, .accepted, .duplicate, .duplicate] := by decide


-- Only the two blocks shown in the paper are reproduced for this case.
def cartExcerptBank : Bank
  | "wheel" => some ⟨"wheel", ["rolling", "component", "that", "contacts", "a", "surface"],
      ["contact"]⟩
  | "contact" => some ⟨"contact", ["surface", "contact", "can", "exert", "a", "force",
      "opposing", "motion"], ["force"]⟩
  | id => bank id

#eval check "cart_published_records" (decide (
  ((select cartExcerptBank ["the", "cart", "wheel", "roll"] 2 80).accepted
      |>.filter (fun a => a.candidate.id != "the") |>.map (·.record.encode)) =
    [[.startRecord, .word "wheel", .definition, .word "rolling", .word "component",
      .word "that", .word "contacts", .word "a", .word "surface", .links, .word "contact", .endRecord],
     [.startRecord, .word "contact", .definition, .word "surface", .word "contact",
      .word "can", .word "exert", .word "a", .word "force", .word "opposing", .word "motion",
      .links, .word "force", .endRecord]]))

end RSE.Fixtures
