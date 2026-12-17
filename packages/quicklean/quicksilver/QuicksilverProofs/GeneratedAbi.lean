namespace QuicksilverProofs.AbiContract

inductive CallConv where
  | c
  | other
  deriving Repr, DecidableEq

inductive AbiType where
  | void
  | bool
  | int (bits : Nat) (signed : Bool)
  | float (bits : Nat)
  | named (tag : String)
  | ptr (isConst : Bool) (nullable : Bool) (many : Bool) (pointee : AbiType)
  | fnPtr (nullable : Bool) (cc : CallConv) (ret : AbiType) (params : List AbiType)
  deriving Repr

structure AbiSig where
  name : String
  cc : CallConv
  ret : AbiType
  params : List AbiType
  deriving Repr

def c_mlx_array_new_data_managed_payload : AbiSig where
  name := "mlx_array_new_data_managed_payload"
  cc := .c
  ret := (.named "mlx_array")
  params := [
    (.ptr false true false (.void)),
    (.ptr true true false (.int 32 true)),
    (.int 32 true),
    (.named "mlx_dtype"),
    (.ptr false true false (.void)),
    (.fnPtr true .c (.void) [(.ptr false true false (.void))])
  ]

def zig_mlx_array_new_data_managed_payload : AbiSig where
  name := "mlx_array_new_data_managed_payload"
  cc := .c
  ret := (.named "mlx_array")
  params := [
    (.ptr false true false (.void)),
    (.ptr true true true (.int 32 true)),
    (.int 32 true),
    (.named "mlx_dtype"),
    (.ptr false true false (.void)),
    (.fnPtr true .c (.void) [(.ptr false true false (.void))])
  ]

-- Audited source spans SHA-256 ecab94344b505639ec37a6d8ed57c973219c483c21112e6303e2d62cde6511a4
end QuicksilverProofs.AbiContract
