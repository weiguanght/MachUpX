"""Frozen original NumPy expressions from commit 9935476. Do not use as a production backend."""
import numpy as np
import warnings

def constant_influence(self):
    with np.errstate(divide='ignore', invalid='ignore'):

        # Bound
        numer = ((self._r_0_mag+self._r_1_mag)[:,:,np.newaxis]*np.cross(self._r_0, self._r_1))
        denom = self._r_0_r_1_mag*(self._r_0_r_1_mag+np.einsum('ijk,ijk->ij', self._r_0, self._r_1))
        V_ji_bound = np.true_divide(numer, denom[:,:,np.newaxis])
        V_ji_bound[np.diag_indices(self._N)] = 0.0 # Ensure this actually comes out to be zero

        # Jointed 0
        numer = (self._r_0_joint_mag+self._r_0_mag)[:,:,np.newaxis]*np.cross(self._r_0_joint, self._r_0)
        denom = self._r_0_r_0_joint_mag*(self._r_0_r_0_joint_mag+np.einsum('ijk,ijk->ij', self._r_0_joint, self._r_0))
        V_ji_joint_0 = np.true_divide(numer, denom[:,:,np.newaxis])

        # Jointed 1
        numer = (self._r_1_joint_mag+self._r_1_mag)[:,:,np.newaxis]*np.cross(self._r_1, self._r_1_joint)
        denom = self._r_1_r_1_joint_mag*(self._r_1_r_1_joint_mag+np.einsum('ijk,ijk->ij', self._r_1, self._r_1_joint))
        V_ji_joint_1 = np.true_divide(numer, denom[:,:,np.newaxis])

        # Sum
        self._V_ji_const = V_ji_bound+V_ji_joint_0+V_ji_joint_1
    return self._V_ji_const

def trailing_influence(self):
    denom = (self._r_0_joint_mag*(self._r_0_joint_mag-np.einsum('ijk,ijk->ij', self._u_trailing_0[np.newaxis], self._r_0_joint)))
    if (np.abs(denom)<self._impingement_threshold).any():
        warnings.warn("""MachUpX detected a trailing vortex impinging upon a control point. This can lead to greatly exaggerated induced velocities at the control point. See "Common Issues" in the documentation for more information. This warning can be suppressed by reducing "impingement_threshold" in the solver parameters.""")
    V_ji_due_to_0 = np.where(denom[:,:,np.newaxis]>1e-13, np.nan_to_num(-np.cross(self._u_trailing_0, self._r_0_joint)/denom[:,:,np.newaxis]), 0.0)

    # Influence of vortex segment 1 after the joint
    denom = (self._r_1_joint_mag*(self._r_1_joint_mag-np.einsum('ijk,ijk->ij', self._u_trailing_1[np.newaxis], self._r_1_joint)))
    if (np.abs(denom)<self._impingement_threshold).any():
        warnings.warn("""MachUpX detected a trailing vortex impinging upon a control point. This can lead to greatly exaggerated induced velocities at the control point. See "Common Issues" in the documentation for more information. This warning can be suppressed by reducing "impingement_threshold" in the solver parameters.""")
    V_ji_due_to_1 = np.where(denom[:,:,np.newaxis]>1e-13, np.nan_to_num(np.cross(self._u_trailing_1, self._r_1_joint)/denom[:,:,np.newaxis]), 0.0)

    # Sum
    # In my definition of V_ji, the first index is the control point, the second index is the horseshoe vortex, and the third index is the vector components
    self._V_ji = 1/(4*np.pi)*(V_ji_due_to_0+self._V_ji_const+V_ji_due_to_1)
    return self._V_ji

def linear_assembly(self):
    # Calculate velocity cross product
    V_inf_and_rot_x_dl = np.cross(self._v_inf_and_rot, self._dl)

    # Calculate A matrix and b vector
    A = np.zeros((self._N,self._N))
    V_ji_dot_u_n = np.einsum('ijk,ik->ij', self._V_ji, self._u_n)
    if self._use_in_plane:
        A[:,:] = -(self._V_inf_in_plane*self._CLa*self._dS)[:,np.newaxis]*V_ji_dot_u_n
        b = self._V_inf_in_plane*self._V_inf_in_plane*self._dS*self._CL
    else:
        A[:,:] = -(self._V_inf*self._CLa*self._dS)[:,np.newaxis]*V_ji_dot_u_n
        b = self._V_inf*self._V_inf*self._dS*self._CL

    # Add diagonal terms
    A[self._diag_ind] += 2.0*np.linalg.norm(V_inf_and_rot_x_dl, axis=1)
    return (A, b)

def jacobian_assembly(self, J, V_ji):
    # Intermediate calcs
    if self._use_in_plane:
        v_iji = np.einsum('ijk,ijk->ij', self._v_i_in_plane[:,np.newaxis,:], V_ji)
    else:
        v_iji = np.einsum('ijk,ijk->ij', self._v_i[:,np.newaxis,:], V_ji)

    # Caclulate Jacobian
    J[:,:] = (2*self._gamma/self._w_i_mag)[:,np.newaxis]*(np.einsum('ijk,ijk->ij', self._w_i[:,np.newaxis,:], np.cross(V_ji, self._dl)))

    if self._use_total_velocity:
        J[:,:] -= (2*self._dS*self._CL)[:,np.newaxis]*v_iji # Comes from taking the derivative of V_i^2 with respect to gamma

    if self._use_in_plane:
        CL_gamma_Re = self._CLRe[:,np.newaxis]*self._c_bar/(self._nu*self._V_i_in_plane)[:,np.newaxis]*v_iji
        CL_gamma_M = self._CLM[:,np.newaxis]/(self._a*self._V_i_in_plane)[:,np.newaxis]*v_iji
    else:
        CL_gamma_Re = self._CLRe[:,np.newaxis]*self._c_bar/(self._nu*self._V_i)[:,np.newaxis]*v_iji
        CL_gamma_M = self._CLM[:,np.newaxis]/(self._a*self._V_i)[:,np.newaxis]*v_iji

    CL_gamma_alpha = self._CLa[:,np.newaxis]*(self._v_a[:,np.newaxis]*np.einsum('ijk,ijk->ij', V_ji, self._u_n[:,np.newaxis])-self._v_n[:,np.newaxis]*np.einsum('ijk,ijk->ij', V_ji, self._u_a[:,np.newaxis]))/(self._v_n*self._v_n+self._v_a*self._v_a)[:,np.newaxis]

    if self._use_total_velocity:
        if self._use_in_plane:
            J[:,:] -= (self._V_i_in_plane_2*self._dS)[:,np.newaxis]*(CL_gamma_alpha+CL_gamma_Re+CL_gamma_M)
        else:
            J[:,:] -= (self._V_i_2*self._dS)[:,np.newaxis]*(CL_gamma_alpha+CL_gamma_Re+CL_gamma_M)
    else:
        if self._use_in_plane:
            J[:,:] -= (self._V_inf_in_plane*self._V_inf_in_plane*self._dS)[:,np.newaxis]*(CL_gamma_alpha+CL_gamma_Re+CL_gamma_M)
        else:
            J[:,:] -= (self._V_inf*self._V_inf*self._dS)[:,np.newaxis]*(CL_gamma_alpha+CL_gamma_Re+CL_gamma_M)

    diag_ind = np.diag_indices(self._N)
    J[diag_ind] += 2*self._w_i_mag
    return J
