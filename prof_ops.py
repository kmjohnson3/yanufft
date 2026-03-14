import os
import torch
import yanufft

if __name__ == "__main__":

    # Test the nufft and nufft_adjoint functions with fake data
    print("Profiling NUFFT and NUFFT Adjoint...")

    # Fake data
    N = 256
    Ncoils = 8
    coil_batch_size = 1


    for ndim in [2,3]:

        if ndim == 3:
            image = torch.zeros((N,N,N)).to(torch.complex64)
            start = N // 4
            end = 3 * N // 4
            image[start:end, start:end, start:end] = 1.0 + 1.0j
            smaps = torch.ones((Ncoils,N,N,N),dtype=torch.complex64)

            # 3D Radial coordinates
            kr = torch.linspace(-N/2, N/2, 2*N+1, dtype=torch.float32)

            def sample_isotropic_directions_torch(n_points, device='cpu'):
                phi = torch.rand(n_points, device=device) * 2 * torch.pi  # Uniform in [0, 2π]
                cos_theta = torch.rand(n_points, device=device) * 2 - 1   # Uniform in [-1, 1]
                theta = torch.acos(cos_theta)                             # θ ∈ [0, π]

                x = torch.sin(theta) * torch.cos(phi)
                y = torch.sin(theta) * torch.sin(phi)
                z = torch.cos(theta)

                return torch.stack((x, y, z), dim=1)

            n_points = 5000
            direction = sample_isotropic_directions_torch(n_points)

            print(f'direction shape: {direction.shape}')
            print(f'kr shape: {kr.shape}')
            coord = direction[:, None, :] * kr[None,:, None]

            coord = coord.reshape(-1,3)  # Reshape to (Npts, 3)
        
        elif ndim == 2:
            
            image = torch.zeros((N,N)).to(torch.complex64)
            start = N // 2
            stop = 3 * N // 4
            image[start:stop, start:stop] = 1.0  + 1.0j
            smaps = torch.ones((Ncoils,N,N),dtype=torch.complex64)

            # 2D Radial coordinates
            kr = torch.linspace(-N/2, N/2, 2*N+1, dtype=torch.float32)

            n_points = N * 4
            angles = torch.linspace(0, 2.0*torch.pi, n_points)
            direction = torch.stack((torch.cos(angles), torch.sin(angles)), dim=1)

            print(f'direction shape: {direction.shape}')
            print(f'kr shape: {kr.shape}')
            coord = direction[:, None, :] * kr[None,:, None]

            coord = coord.reshape(-1,2)  # Reshape to (Npts, 2)


        Npts = coord.shape[0]       

        dcf = torch.ones((Npts,), dtype=torch.float32)
        #dcf = torch.sum(coord**2, dim=-1)

        kdata = torch.ones((Npts,)).to(torch.complex64)
        Ntensor = torch.tensor([N for _ in range(ndim)], dtype=torch.int32)

        if torch.cuda.is_available():
            devices = ["cuda", "cpu"]
        else:
            devices = ["cpu"]


        '''
            Calulate the timing of the NUFFT and NUFFT adjoint operations
        '''


        for device in devices:
            torch_device = torch.device(device)
            coord = coord.to(torch_device)
            image = image.to(torch_device)
            smaps = smaps.to(torch_device)
            dcf = dcf.to(torch_device)

            # YANUFFT Results
            print(f"Profiling on {device} for {ndim}D NUFFT...")
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], # Track both
                with_stack=True          # Record source code lines
                ) as prof:
                
                kdata = yanufft.ops.SENSE.apply(coord, image, smaps, coil_batch_size)

            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))

            filename = f'trace_{device}_{ndim}D_forward.json'
            if os.path.exists(filename):
                os.remove(filename)  # Remove existing file to avoid confusion
            prof.export_chrome_trace(filename)
            
            print(f"Profiling on {device} for {ndim}D NUFFT Adjoint...")
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], # Track both
                with_stack=True          # Record source code lines
                ) as prof:
                
                out_image = yanufft.ops.SENSEadjoint.apply(coord, kdata * dcf, smaps, coil_batch_size)

            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
            
            filename = f'trace_{device}_{ndim}D_adjoint.json'
            if os.path.exists(filename):
                os.remove(filename)  # Remove existing file to avoid confusion
            prof.export_chrome_trace(filename)
