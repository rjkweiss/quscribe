OPENQASM 3.0;
include "stdgates.inc";
// Wire convention: q[0] = top wire; bitstrings read top-to-bottom.
qubit[2] q;
bit[2] c;
h q[0];
h q[1];
// oracle: marks |11>
cz q[0], q[1];
// diffuser
h q[0];
h q[1];
x q[0];
x q[1];
cz q[0], q[1];
x q[0];
x q[1];
h q[0];
h q[1];
c[0] = measure q[0];
c[1] = measure q[1];
