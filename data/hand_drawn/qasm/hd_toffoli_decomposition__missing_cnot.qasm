OPENQASM 3.0;
include "stdgates.inc";
// Wire convention: q[0] = top wire; bitstrings read top-to-bottom.
// AS DRAWN: the second CNOT q[1] -> q[2] of the standard decomposition is missing, so this is NOT a Toffoli.
qubit[3] q;
h q[2];
cx q[1], q[2];
tdg q[2];
cx q[0], q[2];
t q[2];
t q[1];
tdg q[2];
cx q[0], q[2];
t q[2];
cx q[0], q[1];
t q[0];
tdg q[1];
h q[2];
cx q[0], q[1];
