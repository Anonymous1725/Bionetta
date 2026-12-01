use bnum::{BInt, BUint};

pub type Int64 = BInt<1>;
pub type Int128 = BInt<2>;
pub type Int196 = BInt<3>;
pub type Int256 = BInt<4>;
pub type Int512 = BInt<8>;

pub type Uint64 = BUint<1>;
pub type Uint128 = BUint<2>;
pub type Uint196 = BUint<3>;
pub type Uint256 = BUint<4>;
pub type Uint512 = BUint<8>;
