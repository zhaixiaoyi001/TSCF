# Exercises independent SCF and correlation choices and auxiliary assignments.
set(suite scf-ri-cli)
include("${CMAKE_CURRENT_LIST_DIR}/cli_job.cmake")
read_cli_input("${SOURCE}/test/h2o-ri-jk.inp" water)
read_cli_input("${SOURCE}/test/h2o-ri-j.inp" coulomb)
read_cli_input("${SOURCE}/test/h2o-ri-jk-mp2.inp" both)
job(jk "${water}" 0 "SCF integrals = RI-JK"
    "SCF RI cache = memory" "Hartree-Fock energy = -76[.]0267872756")
if(job_output MATCHES "Auxiliary atom |RI metric dimension |AO pairs/block|incremental fock build")
    message(FATAL_ERROR "SCF detail printed without debug")
endif()
string(REPLACE "! HF" "! DEBUG HF" verbose "${water}")
job(debug_jk "${verbose}" 0 "dimension 116, rank 116" "AO pairs/block" "Auxiliary atom 1 O")
string(REPLACE "0 1" "%mp2\nfull natural-orbitals\n%end\n0 1" natural "${both}")
job(natural "${natural}" 0 "Correlation integrals = RI" "wrote MP2 natural orbitals")
string(REPLACE "! RI-MP2 RI-JK cc-pVDZ cc-pVDZ/JK cc-pVDZ/C"
    "! CC-pVDZ/c debug rI-Jk cC-pVdZ Ri-MP2 aug-cc-pVDZ/jK" mixed "${both}")
string(REPLACE "0 1" "%basis\nNewAuxJKGTO O cc-pVDZ/JK\nNewAuxCGTO O def2-SVP/C\n%end\n0 1"
    mixed "${mixed}")
string(REPLACE "0\nH -" "0 NewAuxCGTO aug-cc-pVDZ/c end NewAuxJKGTO \"cc-pVDZ/JK\" end\nH -"
    mixed "${mixed}")
job(mixed "${mixed}" 0 "atom 1 O cc-pVDZ/JK" "atom 2 H cc-pVDZ/JK" "atom 3 H aug-cc-pVDZ/JK"
    "atom 1 O def2-SVP/C" "atom 2 H aug-cc-pVDZ/C" "atom 3 H cc-pVDZ/C")

# Each correlation provider should consume the fitted reference. Existing
# CLI suites cover the corresponding four-center references.
set(geometry "%np 1\n%mem ${cli_memory}\n0 1\n%xyz\nO 0 0 0\nH 0.76 0.59 0\nH -0.76 0.59 0\n%xyz")
foreach(method IN ITEMS MP2 RI-MP2 DLPNO-MP2 RI-DLPNO-MP2 CCSD "CCSD(T)" DLPNO-CCSD RI-DLPNO-CCSD)
    set(aux "")
    if(method MATCHES "^RI-")
        set(aux " cc-pVDZ/C")
    endif()
    job("fit-${method}" "! ${method} RI-JK STO-3G cc-pVDZ/JK${aux}\n${geometry}" 0
        "SCF integrals = RI-JK" "Total energy = ")
    if(RI_LIMIT GREATER_EQUAL 4)
        job("coulomb-${method}" "! ${method} RI-J STO-3G def2/J${aux}\n${geometry}" 0
            "SCF integrals = RI-J" "Total energy = ")
    endif()
endforeach()

set(h2 "%np 2\n%mem ${cli_memory}\n0 1\n%xyz\nH 0 0 0\nH 0 0 0.7408480952642\n%xyz")
string(REPLACE "0 1" "%basis\nNewAuxJGTO H def2/J\n%end\n0 1" assigned "${h2}")
string(REPLACE "H 0 0 0\n" "H 0 0 0 NewAuxJGTO def2/J end\n" assigned "${assigned}")
job(j "! ri-j cc-pvdz RHF debug\n${assigned}" 0 "atom 2 H def2/J" "-1[.]128858075")
job(j_mp2 "! RI-J RI-MP2 def2/J cc-pvdz cc-pVDZ/C\n${h2}" 0 "Correlation integrals = RI")
# PySCF references for the specialized def2 fits at 1.4 bohr.
job(mtzvpp "! HF RI-J def2-mTZVPP Def2-mTZVPP/j VeryTightSCF\n${h2}" 0
    "Hartree-Fock energy = -1[.]13138520")
job(sv_p_jk "! HF RI-JK def2-SV(P) def2-SV(P)/JK VeryTightSCF\n${h2}" 0
    "Hartree-Fock energy = -1[.]12459174")
job(sv_p_c "! RI-MP2 def2-SV(P) def2-SV(P)/C VeryTightSCF\n${h2}" 0
    "MP2 correction energy = -0[.]01577314")
job(missing "! RI-J HF cc-pvdz\n${h2}" 1 "Missing /J auxiliary basis for atom 1")
job(conflict "! HF RI-J RI-JK cc-pvdz\n${h2}" 1 "conflicting")
job(duplicate "! HF RI-JK RI-JK cc-pvdz\n${h2}" 1 "duplicate")
job(duplicate_global "! HF RI-JK cc-pvdz def2/JK cc-pVDZ/JK\n${h2}" 1 "duplicate basis")
job(disabled "! HF cc-pvdz def2/J\n${h2}" 1 "requires RI-J")
job(disabled_override "! HF cc-pvdz\n${assigned}" 1 "NewAuxJGTO requires RI-J")
job(wrong_j "! HF RI-J cc-pvdz def2/JK\n${h2}" 1 "Unknown /J auxiliary")
job(wrong_jk "! HF RI-JK cc-pvdz def2/J\n${h2}" 1 "Unknown /JK auxiliary")
job(wrong_c "! HF RI-JK cc-pvdz cc-pVDZ/C\n${h2}" 1 "requires an RI- method")
string(REPLACE "H def2/J" "H def2/J end" terminated "${assigned}")
job(basis_trailing_end "! HF RI-J cc-pvdz\n${terminated}" 1 "expected NewAuxJGTO ELEMENT NAME")
string(REPLACE "H def2/J" "H def2/J NewAuxJGTO H def2/J" joined "${assigned}")
job(basis_same_line "! HF RI-J cc-pvdz\n${joined}" 1 "expected NewAuxJGTO ELEMENT NAME")
string(REPLACE "H def2/J" "H def2/J\nNewAuxJGTO h def2/J" dup "${assigned}")
job(duplicate_element "! HF RI-J cc-pvdz\n${dup}" 1 "duplicate auxiliary element")
string(REPLACE "0 NewAuxJGTO" "0 NewAuxJGTO def2/J end NewAuxJGTO" dup "${assigned}")
job(duplicate_atom "! HF RI-J cc-pvdz\n${dup}" 1 "duplicate auxiliary assignment")
job(no_shells "! HF RI-JK cc-pvdz cc-pVDZ/JK\n%np 1\n%mem ${cli_memory}\n0 1\n%xyz\nHe 0 0 0\n%xyz"
    1 "Missing auxiliary shells for atom 1 He cc-pVDZ/JK")
string(REPLACE "cc-pVDZ/JK" "cc-pV5Z/JK" high "${verbose}")
if(RI_LIMIT LESS 6)
    job(high "${high}" 1 "atom 1 O cc-pV5Z/JK requires l=6" "TSCF_LIBINT2_RI_MAX_AM=6")
else()
    job(high "${high}" 0 "atom 1 O cc-pV5Z/JK" "-76[.]02680755")
endif()
if(RI_LIMIT LESS 4)
    job(j_limit "${coulomb}" 1 "atom 1 O def2/J requires l=4" "TSCF_LIBINT2_RI_MAX_AM=4")
else()
    job(def2 "${coulomb}" 0 "-75[.]961134057")
    job(ecp "! MP2 RI-J def2/J\n%np 1\n%mem ${cli_memory}\n0 1\n%basis\nI cc-pVDZ-PP\nH cc-pVDZ\n%end\n%xyz\nH 0 0 0\nI 0 0 1.61\n%xyz"
        0 "ECP on atom 2 replaces 28 core electrons" "Frozen occupied orbitals = 4")
endif()
if(RI_LIMIT GREATER_EQUAL 5)
    string(REPLACE "cc-pVDZ/JK" "cc-pVQZ/JK" qz "${verbose}")
    job(qz "${qz}" 0 "atom 1 O cc-pVQZ/JK" "-76[.]02680919")
endif()
