namespace RSE

abbrev Sense := String

inductive Token where
  | word (text : String)
  | startRecord | definition | links | separator | endRecord | eos
  deriving DecidableEq, Repr

structure Record where
  id : Sense
  definition : List String
  links : List Sense
  deriving DecidableEq, Repr

def Record.encode (r : Record) : List Token :=
  [.startRecord, .word r.id, .definition] ++ r.definition.map .word ++
    [.links] ++ (r.links.map Token.word).intersperse .separator ++ [.endRecord]

abbrev Bank := Sense → Option Record

structure Config where
  bank : Bank
  resolve : String → List Sense
  tokenize : String → List Token
  contextLimit : Nat

def Config.WellFormed (c : Config) : Prop :=
  ∀ id r, c.bank id = some r → r.id = id

structure Candidate where
  id : Sense
  parent : Option Sense
  path : List Nat
  deriving DecidableEq, Repr

structure Acceptance where
  candidate : Candidate
  record : Record
  depth : Nat
  deriving DecidableEq, Repr

def roots (ids : List Sense) : List Candidate :=
  ids.zipIdx |>.map fun (id, i) => ⟨id, none, [i]⟩

def children (p : Candidate) (r : Record) : List Candidate :=
  r.links.zipIdx |>.map fun (id, i) => ⟨id, some p.id, p.path ++ [i]⟩

def effectiveBudget (c : Config) (source : List Token) (budget : Nat) : Nat :=
  min budget (c.contextLimit - source.length - 1)

end RSE
