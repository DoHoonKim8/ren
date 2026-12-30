from enum import IntEnum, Enum, auto


class AxisType(IntEnum):
    WEAK = auto()  # Independent iterations may run in parallel.
    LOOP = auto()  # Iterations run in order.
    GLOBAL = auto()  # Workgroup coordinate in the grid.
    LOCAL = auto()  # Work item coordinate in the workgroup.


class Op(IntEnum):
    # -- ALU --
    ADD = auto()
    SUB = auto()
    MUL = auto()
    IDIV = auto()  # Integer division
    NEG = auto()
    MOD_REDUCE = auto()  # Modular reduction: brings value back to canonical form [0, p) per RNS limb

    # -- Ring: high-level HE ops lowered during scheduling --
    AUTOMORPHISM = auto()  # Galois automorphism sigma_k: X -> X^k, permutes coefficients (arg=k)
    RESCALE = auto()  # Rescale a polynomial to the destination RNS basis
    ROTATE = auto()  # Multiply a polynomial by X^k (arg=k)
    TO_RING = auto()  # Ring conversion: extension (adds limbs) or view/subset (reinterprets with offset)

    # -- Conversion: domain/representation transforms that require dedicated kernels --
    TO_RNS = auto()  # Decompose single-modulus value into RNS (multi-limb) representation
    FROM_RNS = auto()  # Reconstruct single-modulus value from RNS limbs
    NTT = auto()  # Forward Number Theoretic Transform: COEFF -> NTT domain
    INTT = auto()  # Inverse NTT: NTT -> COEFF domain

    # -- Graph structure --
    SINK = auto()  # Collect outputs or group effects that share a loop exit
    CONST = auto()  # Scalar constant (arg=value); ring semantics applied by AS_RING wrapper

    # -- Elementwise indexing and lowered kernel ops --
    AND = auto()  # Bitwise AND (index masking, e.g. idx & (n-1) for coeff-index extraction)
    MOD = auto()  # Integer modulo
    BITREVERSE = auto()  # Reverse bottom arg bits of src (arg=n_power), used in NTT index mapping
    WHERE = auto()  # Ternary select: WHERE(cond, true_val, false_val)
    CMPEQ = auto()  # Equality comparison, returns bool
    CMPLT = auto()  # Less-than comparison, returns bool
    CAST = auto()  # Integer width conversion to dtype: widening zero-extends, narrowing keeps the low bits
    SHL = auto()  # Left shift by src[1] in [0, width), wrapping at the result width
    SHR = auto()  # Logical right shift by src[1] in [0, width)

    # -- Kernel IR: indexing + memory ops in lowered kernels --
    PARAM = auto()  # Positional storage or by-value scalar parameter in a call body
    CONST_ARRAY = auto()  # Immutable typed values addressed by INDEX/LOAD
    GIDX = auto()  # Global work item index, src=(size,)
    SPECIAL = auto()  # Hardware coordinate, src=(extent,), arg=(GLOBAL or LOCAL, dimension)
    INDEX = auto()  # Pointer arithmetic: INDEX(slot, idx_expr) computes address
    GETADDR = auto()  # Address of storage or an indexed element
    LOAD = auto()  # Dereference: LOAD(INDEX(...)) reads from buffer
    STORE = auto()  # Write an indexed element or a whole buffer
    BARRIER = auto()  # Workgroup synchronization after the shared stores in src
    RANGE = auto()  # Index in [0, src[0]), arg=(axis type, kernel-local id)
    END = auto()  # Loop exit: END(body, RANGE) runs body once per iteration; consumers run after the loop

    # -- Scheduling / materialization --
    BUFFERIZE = auto()  # Marks a materialization point - lowered to ALLOC + STORE + AFTER
    CONTIGUOUS = auto()  # Marks "needs contiguous access" - lowered to BUFFER_VIEW or BUFFERIZE
    TABLE = auto()  # Read-only table bound to a device buffer at link time
    BUFFER_VIEW = auto()  # Zero-copy view: src=(base,), arg=(result element count, offset in source elements)
    COPY = auto()  # Lazy transfer to another device, scheduled as a whole-buffer STORE
    BUFFER = auto()  # Owned storage: arg=ParamArg with backing Buffer, or internal kernel storage (REG or LOCAL)
    EXTERN = auto()  # Buffer supplied when linking an exported computation
    ALLOC = auto()  # Storage request bound per invocation: arg=ParamArg
    DEVICE = auto()  # Device tag (arg=device_name string, e.g. "cuda:0")
    AS_RING = auto()  # Metadata wrapper: attaches ring + domain without changing storage
    CALL = auto()  # Callable body and positional input/output bindings: src=(body, bindings...)
    NATIVE = auto()  # Native function name or inline target code
    LINEAR = auto()  # Sequence of CALLs in execution order, optionally wrapped in AFTER for replay
    PROGRAM = auto()  # SINK with launch metadata, followed by SOURCE and BINARY for compiled kernels
    SOURCE = auto()  # Rendered or handwritten kernel source
    BINARY = auto()  # Compiled kernel image, independent of the runtime context
    AFTER = auto()  # Dependency edge: AFTER(value, *deps) passes through value after deps complete

    # -- Randomness --
    RANDOM = auto()  # Generate a random ring element according to a specified distribution

    def __str__(self):
        return Enum.__str__(self)

    def __repr__(self):
        return str(self)

    def is_commutative(self) -> bool:
        return self in GroupOp.Commutative


class GroupOp:
    Unary = frozenset({Op.NEG, Op.MOD_REDUCE, Op.BITREVERSE})
    Binary = frozenset({Op.ADD, Op.SUB, Op.MUL, Op.IDIV, Op.AND, Op.MOD, Op.CMPEQ, Op.CMPLT, Op.SHL, Op.SHR})
    Ternary = frozenset({Op.WHERE})
    ALU = Unary | Binary | Ternary
    Elementwise = ALU | {Op.CAST}

    Conversion = frozenset({Op.NTT, Op.INTT, Op.TO_RNS, Op.FROM_RNS, Op.TO_RING, Op.RESCALE})
    Memory = frozenset({Op.PARAM, Op.GIDX, Op.SPECIAL, Op.INDEX, Op.LOAD, Op.STORE, Op.BARRIER})
    Defines = frozenset({Op.TABLE, Op.BUFFER, Op.ALLOC, Op.PARAM, Op.EXTERN})
    Metadata = frozenset({Op.AS_RING, Op.AFTER})

    # Op properties
    Commutative = frozenset({Op.ADD, Op.MUL, Op.AND, Op.CMPEQ})
    Associative = frozenset({Op.ADD, Op.MUL, Op.AND})

    # Ops that require reduced (mod-canonical) inputs
    ReducedInputs = frozenset({Op.SUB, Op.NEG, Op.MUL})

    # Ops that define storage or do not need a BUFFERIZE marker.
    AlwaysRealized = Defines | frozenset({Op.CONST, Op.STORE, Op.BUFFERIZE, Op.CONTIGUOUS, Op.DEVICE})
