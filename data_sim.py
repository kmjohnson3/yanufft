import torch

__all__ = ['sample_isotropic_directions_torch', 'sample_golden_angle_directions_torch', 'get_coordinates3D_radial', 'get_coordinates2D_radial', 'get_data3D', 'get_data2D']

def sample_isotropic_directions_torch(n_points, device='cpu'):
    phi = torch.rand(n_points, device=device) * 2 * torch.pi  # Uniform in [0, 2π]
    cos_theta = torch.rand(n_points, device=device) * 2 - 1   # Uniform in [-1, 1]
    theta = torch.acos(cos_theta)                             # θ ∈ [0, π]

    x = torch.sin(theta) * torch.cos(phi)
    y = torch.sin(theta) * torch.sin(phi)
    z = torch.cos(theta)

    return torch.stack((x, y, z), dim=1)

def sample_golden_angle_directions_torch(n_points, device='cpu'):
    theta = torch.arange(n_points, device=device) * 2.399963229728653  # Golden angle in radians
    
    x = torch.sin(theta)
    y = torch.cos(theta)
    
    return torch.stack((x, y), dim=1)

def get_coordinates3D_radial(N, n_points, device='cpu'):
    kr = torch.linspace(-N/2 + 5, N/2 - 5, 2*N+1, dtype=torch.float32, device=device)
    direction = sample_isotropic_directions_torch(n_points, device=device)
    coord = direction[:, None, :] * kr[None,:, None]

    return coord.reshape(-1,3)  # Reshape to (Npts, 3)

def get_coordinates2D_radial(N, n_points, device='cpu'):
    kr = torch.linspace(-N/2 + 5, N/2 - 5, 2*N+1, dtype=torch.float32, device=device)
    direction = sample_golden_angle_directions_torch(n_points, device=device)
    coord = direction[:, None, :] * kr[None,:, None]

    return coord.reshape(-1,2)  # Reshape to (Npts, 2)


def get_data3D(N, Ncoils, n_points, device='cpu'):
    image = torch.zeros((N,N,N), dtype=torch.complex64, device=device)
    start = N // 4
    stop = 3 * N // 4
    image[start:stop,start:stop,start:stop] = 1.0
    smaps = torch.randn((Ncoils,N,N,N),dtype=torch.complex64, device=device)
    
    #  smoothing of sensitivity maps to make them more realistic
    kernel = torch.ones((15,15,15), dtype=smaps.dtype, device=device)
    smaps = torch.nn.functional.conv3d(smaps[:, None], kernel[None,None,:,:,:], padding=7).squeeze(1)

    smaps /= torch.sqrt(torch.sum(torch.abs(smaps)**2, dim=0, keepdim=True))  # Normalize sensitivity maps

    coord = get_coordinates3D_radial(N, n_points=n_points, device=device)

    Npts = coord.shape[0]       

    dcf = torch.ones((Npts,), dtype=torch.float32, device=device)
    dcf = torch.sum(coord**2, dim=-1)

    kdata = torch.ones((Npts,), dtype=torch.complex64, device=device)
    Ntensor = torch.tensor([N,N,N], device=device)

    return image, smaps, coord, dcf, kdata, Ntensor

def get_data2D(N, Ncoils, n_points, device='cpu'):
    image = torch.zeros((N,N), dtype=torch.complex64, device=device)
    start = N // 4
    stop = 3 * N // 4
    image[start:stop,start:stop] = 1.0

    smaps = torch.randn((Ncoils,N,N),dtype=torch.complex64, device=device)

    #  smoothing of sensitivity maps to make them more realistic
    kernel = torch.ones((15,15), dtype=smaps.dtype, device=device)
    smaps = torch.nn.functional.conv2d(smaps[:,None], kernel[None,None,:,:], padding=7).squeeze(1)

    smaps /= torch.sqrt(torch.sum(torch.abs(smaps)**2, dim=0, keepdim=True))  # Normalize sensitivity maps

    coord = get_coordinates2D_radial(N, n_points=n_points, device=device)

    Npts = coord.shape[0]       

    dcf = torch.ones((Npts,), dtype=torch.float32, device=device)
    dcf = torch.sqrt(torch.sum(coord**2, dim=-1))

    kdata = torch.ones((Npts,), dtype=torch.complex64, device=device)
    Ntensor = torch.tensor([N,N], device=device)

    return image, smaps, coord, dcf, kdata, Ntensor
