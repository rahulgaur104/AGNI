The restricted ``"dense"`` solve on the Lobatto and Gauss-Radau-Jacobi bases
orders the represented space so that two thirds of ``U^H A U`` is block diagonal
over the radial shells, builds a third of it and factors the shell blocks and a
Schur complement instead of the whole matrix. Same ``gamma^2``; on QH at
48x48x16, ``mpol = 8``, ``ntor = 7``, 10.0 GB instead of 22.5 GB and 30 s instead
of 37 s per solve; on the DSHAPE tokamak at 128x128, 2.2 s instead of 6.4 s.
