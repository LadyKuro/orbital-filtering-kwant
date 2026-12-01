import numpy as np
import kwant
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt

Lz = np.array([[0, 0, 0],
               [0, 0, -1j],
               [0, 1j, 0]])


class Rotated2D:
    def __init__(self, onsite_energy, Vpi, Vsigma, L, L_central, width, a, theta, coupling,
                 interface_cutoff=None):
        """
        interface_cutoff : float or None, in units of a.
            None  -> each lead site at an interface is bonded to its single
                     nearest site of the rotated lattice.
            r_c   -> each lead site is bonded to every rotated site within
                     distance r_c * a; if there is none, to its nearest one.
            Every interface bond uses Eq. (11): coupling * (a/d)^2 * T(phi).
            Use a <= r_c * a < sqrt(2) a to keep the theta = 0 limit exact.
        """
        # store physical parameters
        self.width = width
        self.L = L
        self.L_central = L_central
        self.a = a
        self.theta = theta
        self.e = onsite_energy
        self.Vpi = Vpi
        self.Vsigma = Vsigma
        self.norb = 3
        self.coupling = coupling
        self.interface_cutoff = interface_cutoff

        # precompute regions
        self.L1 = L // 2 - L_central // 2
        self.L2 = L_central
        self.L3 = L - self.L1 - self.L2

        # rotation matrix
        self.R = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)]
        ])

        # bounding box
        self.x_min = self.L1 * a
        self.x_max = (self.L1 + self.L2) * a
        self.y_min = 0
        self.y_max = width * a

        self.syst = None


    # ============================================================
    #  Hopping matrices
    # ============================================================
    def t0(self):
        """On-site potential."""
        return self.e * np.eye(3)

    def t1(self, angle):
        """Standard SK hopping along x direction."""
        v1, v2 = self.Vpi, self.Vsigma
        c, s = np.cos(angle), np.sin(angle)
        return np.array([
            [v1, 0, 0],
            [0, v1*c*c + v2*s*s, -(v1 - v2)*c*s],
            [0, -(v1 - v2)*c*s, v1*s*s + v2*c*c]
        ])

    def t2(self, angle):
        """Standard SK hopping along y direction."""
        v1, v2 = self.Vpi, self.Vsigma
        c, s = np.cos(angle), np.sin(angle)
        return np.array([
            [v1, 0, 0],
            [0, v2*c*c + v1*s*s, -(v2 - v1)*c*s],
            [0, -(v2 - v1)*c*s, v2*s*s + v1*c*c]
        ])

    def t_direction(self, phi, dist):
        """General Slater-Koster hopping for arbitrary direction."""
        v1, v2 = self.Vpi, self.Vsigma
        c, s = np.cos(phi), np.sin(phi)

        t = np.zeros((3, 3))
        t[0, 0] = v1
        t[1,1] = v1*c*c + v2*s*s
        t[2,2] = v1*s*s + v2*c*c

        t_xy = (v2 - v1) * c * s     # (Vsigma - Vpi) cos(phi) sin(phi), as in t1/t2 and Eq. (10)
        t[1, 2] = t_xy
        t[2, 1] = t_xy

        # distance correction
        t *= self.coupling*(self.a / dist)**2
        return t


    # ============================================================
    #  Geometry helpers
    # ============================================================
    def rot(self, i, j):
        return self.R @ np.array([i, j])



    # ============================================================
    #  Build steps
    # ============================================================
    def add_square_region(self, syst, lat):
        """Insert left and right square regions."""
        for x in list(range(self.L1)) + list(range(self.L1 + self.L2, self.L1 + self.L2 + self.L3)):
            for y in range(self.width):
                syst[lat(x, y)] = self.t0()

        syst[kwant.builder.HoppingKind((1, 0), lat, lat)] = self.t1(0)
        syst[kwant.builder.HoppingKind((0, 1), lat, lat)] = self.t2(0)

    def add_rotated_region(self, syst, lat_rot):
        """Insert region defined on rotated lattice."""
        a = self.a
        rotated_sites = []

        # find minimal index extent enclosing bounding box
        indices = [
            lat_rot.closest([x, y])
            for x in [self.x_min, self.x_max]
            for y in [self.y_min, self.y_max]
        ]
        indices = np.array(indices)
        i_min, j_min = indices.min(axis=0)
        i_max, j_max = indices.max(axis=0)

        # fill the rotated region
        for i in range(i_min, i_max + 1):
            for j in range(j_min, j_max + 1):
                x, y = self.rot(i, j)
                if (self.x_min-0.5*a <= x < self.x_max-0.5*a
                    and self.y_min-0.5*a <= y < self.y_max - 0.5*a):
                    site = lat_rot(i, j)
                    syst[site] = self.t0()
                    rotated_sites.append(site)

        # nearest-neighbor hoppings (rotated orientation)
        syst[kwant.builder.HoppingKind((1, 0), lat_rot, lat_rot)] = self.t1(self.theta)
        syst[kwant.builder.HoppingKind((0, 1), lat_rot, lat_rot)] = self.t2(self.theta)


        return rotated_sites

    def add_interface_coupling(self, syst, lat, rotated_sites):
        a = self.a

        r_c = self.interface_cutoff
        # candidate rotated sites must reach at least r_c beyond the lead column
        window = 2 * a if r_c is None else max(2 * a, (r_c + 1) * a)

        def build_interface(x_sq, x_rot):
            sq_sites = [s for s in syst.sites() if s.family == lat and np.isclose(s.pos[0], x_sq)]
            rot_sites = [s for s in rotated_sites if abs(s.pos[0] - x_rot) < window]

            if not rot_sites:
                print(f"Warning: No interface rotated sites found at x_rot={x_rot}.")
                return

            tree = cKDTree([s.pos for s in rot_sites])
            for sq in sq_sites:
                idxs = [] if r_c is None else tree.query_ball_point(sq.pos, r=r_c * a)
                if not idxs:                      # no cutoff, or nothing within it
                    idxs = [tree.query(sq.pos)[1]]
                for idx in idxs:
                    rot_site = rot_sites[idx]
                    d = rot_site.pos - sq.pos
                    dist = np.linalg.norm(d)
                    phi = np.arctan2(d[1], d[0])
                    syst[sq, rot_site] = self.t_direction(phi, dist)

        # Build left and right interfaces
        build_interface(x_sq=a*(self.L1 - 1), x_rot=self.L1*a)
        build_interface(x_sq=a*(self.L1 + self.L2), x_rot=(self.L1 + self.L2)*a)


    def attach_leads(self, syst, lat):
        """Attach left and right square leads."""
        a = self.a

        # The lead Hamiltonian is diagonal in orbital space, so every lead
        # mode can be chosen as a pure pz, py or px mode. Telling Kwant
        # this fixes the basis inside degenerate subspaces (e.g. py and pz
        # modes with equal k), which the envelope formula relies on.
        Q = np.diag([0, 1, 2])                   # pz, py, px

        # left lead
        sym_left = kwant.TranslationalSymmetry((-a, 0))
        lead_left = kwant.Builder(sym_left, conservation_law=Q)
        for y in range(self.width):
            lead_left[lat(0, y)] = self.t0()
        lead_left[kwant.builder.HoppingKind((1, 0), lat, lat)] = self.t1(0)
        lead_left[kwant.builder.HoppingKind((0, 1), lat, lat)] = self.t2(0)
        syst.attach_lead(lead_left)

        # right lead
        sym_right = kwant.TranslationalSymmetry((a, 0))
        lead_right = kwant.Builder(sym_right, conservation_law=Q)
        for y in range(self.width):
            lead_right[lat(self.L1 + self.L2 + self.L3, y)] = self.t0()
        lead_right[kwant.builder.HoppingKind((1, 0), lat, lat)] = self.t1(0)
        lead_right[kwant.builder.HoppingKind((0, 1), lat, lat)] = self.t2(0)
        syst.attach_lead(lead_right)


    # ============================================================
    #  Main builder method
    # ============================================================
    def build_system_2D(self):
        a = self.a
        lat = kwant.lattice.square(a, norbs=3)
        lat_rot = kwant.lattice.Monatomic((self.R @ lat.prim_vecs).T, norbs=3)

        syst = kwant.Builder()

        # Build square parts
        self.add_square_region(syst, lat)

        # Build rotated region
        rotated_sites = self.add_rotated_region(syst, lat_rot)

        # Interfaces
        self.add_interface_coupling(syst, lat, rotated_sites)

        # Leads
        self.attach_leads(syst, lat)

        return syst.finalized()

    def build(self):
        if self.width < 2:
            raise ValueError("Rotated2D requires width >= 2 (a truly 2D junction).")
        self.syst = self.build_system_2D()
        return self.syst

    def plot(self, path=None):
        if self.syst is None:
            raise ValueError("System not built yet. Call build() before plotting.")
        kwant.plot(self.syst)
        if path is not None:
            plt.savefig(path, dpi=600)
        plt.show()

    # -------------------------------------------------------------
    # Helper: returns wavefunctions reshaped into (modes, sites, norb)
    # -------------------------------------------------------------
    def _get_modes(self, energy, lead):
        wf = kwant.wave_function(self.syst, energy)
        psi = wf(lead)
        norb = self.norb
        n_sites = len(list(self.syst.sites))
        modes = psi.reshape(-1, n_sites, norb)
        return modes


    # -------------------------------------------------------------
    #  Spectrum open and closed
    # -------------------------------------------------------------

    def build_middle_finite(self):
        a = self.a
        lat_rot = kwant.lattice.Monatomic(
            (self.R @ kwant.lattice.square(a).prim_vecs).T,
            norbs=3
        )

        syst = kwant.Builder()

        # bounding box of middle region
        x_min = self.L1 * a
        x_max = (self.L1 + self.L2) * a
        y_min = 0
        y_max = self.width * a

        # determine index range covering box
        indices = [
            lat_rot.closest([x, y])
            for x in [x_min, x_max]
            for y in [y_min, y_max]
        ]
        indices = np.array(indices)
        i_min, j_min = indices.min(axis=0)
        i_max, j_max = indices.max(axis=0)

        # fill region
        for i in range(i_min, i_max + 1):
            for j in range(j_min, j_max + 1):
                x, y = self.rot(i, j)
                if (x_min-0.5*a <= x < x_max-0.5*a and
                    y_min-0.5*a <= y < y_max-0.5*a):
                    syst[lat_rot(i, j)] = self.t0()

        # hoppings
        syst[kwant.builder.HoppingKind((1, 0), lat_rot, lat_rot)] = self.t1(self.theta)
        syst[kwant.builder.HoppingKind((0, 1), lat_rot, lat_rot)] = self.t2(self.theta)

        return syst.finalized()

    def middle_spectrum(self):
        syst_mid = self.build_middle_finite()
        H = syst_mid.hamiltonian_submatrix(sparse=False)
        evals = np.linalg.eigvalsh(H)
        return evals


    # -------------------------------------------------------------
    #  Spatially resolved ⟨O(x)⟩ using binned averaging
    # -------------------------------------------------------------
    def compute_operator_binned(
            self,
            operator,
            energy=0,
            lead=0,
            binning_coeff=1.0,
            summed_over_modes=False,
            return_wfs = False,
            normed=True):

        """
        Compute ⟨O⟩(x) for an arbitrary orbital operator O using
        density-weighted binning along x.

        Per bin b and mode m:
            O_m(b) = Σ_{sites∈b} ⟨ψ|O|ψ⟩ / Σ_{sites∈b} ⟨ψ|ψ⟩   (normed=True)
            O_m(b) = Σ_{sites∈b} ⟨ψ|O|ψ⟩                        (normed=False)

        With summed_over_modes=True, numerators and norms are summed
        over modes *before* dividing, i.e. the polarization of an
        equal mixture of all incoming modes.
        """

        # --- extract site positions ---
        sites = list(self.syst.sites)
        positions = np.array([s.pos for s in sites])
        x = positions[:, 0]
        x_min, x_max = x.min(), x.max()

        # --- compute number of bins (binning_coeff=1 -> ~1 bin per column) ---
        default_bins = max(1, int(round((x_max - x_min) / self.a)) + 1)
        n_bins = max(1, int(default_bins * binning_coeff))

        edges = np.linspace(x_min, x_max, n_bins + 1)
        bin_centers = 0.5 * (edges[:-1] + edges[1:])
        # clip so sites at x == x_max land in the last bin instead of index n_bins
        bin_idx = np.clip(np.digitize(x, edges) - 1, 0, n_bins - 1)

        # --- get modes (modes, sites, norb) ---
        modes = self._get_modes(energy, lead)
        n_modes, n_sites, norb = modes.shape

        operator = np.asarray(operator)
        if operator.shape != (norb, norb):
            raise ValueError(
                f"Operator has wrong shape {operator.shape}, expected {(norb, norb)}")

        # --- per-site numerators ⟨ψ|O|ψ⟩ and norms ⟨ψ|ψ⟩, all sites at once ---
        numer_sites = np.einsum(
            "msi,ij,msj->ms", modes.conj(), operator, modes).real   # (m, sites)
        norm_sites = np.einsum(
            "msi,msi->ms", modes.conj(), modes).real                # (m, sites)

        # --- accumulate into bins (density-weighted) ---
        numer_bins = np.zeros((n_modes, n_bins))
        norm_bins = np.zeros((n_modes, n_bins))
        for b in range(n_bins):
            site_list = np.where(bin_idx == b)[0]
            if len(site_list) == 0:
                continue
            numer_bins[:, b] = numer_sites[:, site_list].sum(axis=1)
            norm_bins[:, b] = norm_sites[:, site_list].sum(axis=1)

        if n_modes == 0:
            print("Warning: no propagating modes at this energy.")

        # --- optionally form the unpolarized mixture over modes FIRST ---
        if summed_over_modes:
            numer_bins = numer_bins.sum(axis=0, keepdims=True)  # (1, n_bins)
            norm_bins = norm_bins.sum(axis=0, keepdims=True)

        # --- divide (or not) ---
        if normed:
            O_total = np.zeros_like(numer_bins)
            valid = norm_bins > 1e-12
            O_total[valid] = numer_bins[valid] / norm_bins[valid]
        else:
            O_total = numer_bins

        if return_wfs:
            # binned probability density (summed over sites in bin)
            wfs_binned = norm_bins.copy()
            return bin_centers, O_total, wfs_binned

        return bin_centers, O_total

    # -------------------------------------------------------------
    #  Transmitted orbital state (Sec. III.C and its appendix)
    # -------------------------------------------------------------
    def _label_lead_modes(self, sm, lead, outgoing):
        """
        Orbital, transverse channel and norm of the propagating modes of a lead.

        Returns (orb, chan, g): orb in {0: pz, 1: py, 2: px}, chan in 1..W,
        g = <u_n|u_n> = 1/|v_n| (Kwant normalizes modes to unit current).
        Modes are pure orbitals because the leads carry a conservation law.
        """
        modes = sm.lead_info[lead]
        n = modes.wave_functions.shape[1] // 2           # incoming first, then outgoing
        wf = modes.wave_functions[:, n:] if outgoing else modes.wave_functions[:, :n]
        nuc = wf.shape[0] // self.norb
        u = wf.T.reshape(-1, nuc, self.norb)              # (mode, site, orbital)

        j = np.array([s.pos[1] for s in self.syst.leads[lead].sites[:nuc]]) / self.a + 1
        c = np.arange(1, self.width + 1)
        phi = np.sqrt(2 / (self.width + 1)) * np.sin(np.outer(c, j) * np.pi / (self.width + 1))

        w_orb = np.sum(np.abs(u) ** 2, axis=1)            # (mode, orbital)
        orb = np.argmax(w_orb, axis=1)
        proj = np.sum(np.abs(np.einsum('cs,msi->mci', phi, u)) ** 2, axis=2)
        chan = 1 + np.argmax(proj, axis=1)
        return orb, chan, w_orb.sum(axis=1)

    def transmitted_orbital_state(self, energy=0.0):
        """
        Transmitted orbital state in the right lead for an unpolarized
        (equal-flux) injection of all incoming left-lead modes.

        With A = sqrt(G) t (density amplitudes) and D = A A^dagger, each
        channel c with both (py, c) and (px, c) open defines a pseudospin:
            w_c     = D_yy + D_xx                      channel density
            s_perp  = 2 |D_xy| / w_c                   dipole oscillation amplitude
            s_z     = (D_yy - D_xx) / w_c              quadrupole (conserved)
            delta   = arg D_xy                         precession phase at x = 0
            purity  = sqrt(s_perp^2 + s_z^2)
        and
            Lz_max  = sum_c 2|D_xy| / Tr D  = f * s_perp_mean
            f       = sum_c w_c / Tr D                 share of density able to carry Lz
            s_perp_mean = sum_c w_c s_perp / sum_c w_c (in-plane polarization)
            T       = Tr(t t^dagger)                   flux transmission

        Also returned for per-input analysis: A, and the labels
        (orb_out, chan_out), (orb_in, chan_in) of its rows and columns.
        """
        sm = kwant.smatrix(self.syst, energy)
        t = sm.submatrix(1, 0)                            # (n_out_R, n_in_L)
        out = dict(T=0.0, trD=0.0, Lz_max=0.0, f=0.0, s_perp_mean=np.nan,
                   purity_mean=np.nan, channels=np.zeros(0, int),
                   w=np.zeros(0), s_perp=np.zeros(0), s_z=np.zeros(0),
                   delta=np.zeros(0), purity=np.zeros(0))
        if t.size == 0:                                   # closed lead
            return out

        orb_out, chan_out, g_out = self._label_lead_modes(sm, 1, outgoing=True)
        orb_in, chan_in, _ = self._label_lead_modes(sm, 0, outgoing=False)
        A = np.sqrt(g_out)[:, None] * t
        D = A @ A.conj().T
        trD = np.real(np.trace(D))
        out.update(T=np.sum(np.abs(t) ** 2), trD=trD, A=A,
                   orb_out=orb_out, chan_out=chan_out,
                   orb_in=orb_in, chan_in=chan_in)

        ch, w, Dxy, Dyy, Dxx = [], [], [], [], []
        for c in range(1, self.width + 1):
            ny = np.flatnonzero((orb_out == 1) & (chan_out == c))
            nx = np.flatnonzero((orb_out == 2) & (chan_out == c))
            if len(ny) == 1 and len(nx) == 1:             # both open -> pseudospin exists
                ny, nx = ny[0], nx[0]
                ch.append(c)
                Dyy.append(np.real(D[ny, ny]))
                Dxx.append(np.real(D[nx, nx]))
                Dxy.append(D[nx, ny])
        if not ch or trD <= 0.0:
            return out

        Dyy, Dxx, Dxy = np.array(Dyy), np.array(Dxx), np.array(Dxy)
        w = Dyy + Dxx
        with np.errstate(invalid='ignore', divide='ignore'):
            s_perp = 2 * np.abs(Dxy) / w
            s_z = (Dyy - Dxx) / w
        purity = np.hypot(s_perp, s_z)
        wsum = w.sum()
        out.update(channels=np.array(ch), w=w, s_perp=s_perp, s_z=s_z,
                   delta=np.angle(Dxy), purity=purity,
                   Lz_max=2 * np.abs(Dxy).sum() / trD,
                   f=wsum / trD)
        if wsum > 0:
            out.update(s_perp_mean=np.sum(w * s_perp) / wsum,
                       purity_mean=np.sum(w * purity) / wsum)
        return out

    def transmitted_Lz_envelope(self, energy=0.0):
        """
        L_z^max of Eq. (Lzmax); see transmitted_orbital_state for the rest.
        Kept for the existing figure scripts: returns 0 when (almost) nothing
        is transmitted. New analyses should mask with state["T"] instead.
        """
        s = self.transmitted_orbital_state(energy)
        return 0.0 if s["trD"] <= 1e-14 else s["Lz_max"]
