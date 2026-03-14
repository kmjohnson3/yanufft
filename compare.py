import torch
import yanufft

if __name__ == "__main__":

    # Test the nufft and nufft_adjoint functions with fake data
    print("Testing NUFFT and NUFFT Adjoint...")

    # Fake data
    N = 256
    Ncoils = 1
    coil_batch_size = 1    

    # Benchmarking for rough comparisons
    if torch.cuda.is_available():
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
    else:
        start_event = None
        end_event = None

    for ndim in [3,2]:

        if ndim == 3:
            image = torch.zeros((N,N,N)).to(torch.complex64)
            start = N // 4
            end = 3 * N // 4
            image[start:end, start:end, start:end] = 1.0 + 1.0j
            smaps = torch.randn((Ncoils,N,N,N),dtype=torch.complex64)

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
            start = N // 4
            stop = 3 * N // 4
            image[start:stop, start:stop] = 1.0  + 1.0j
            smaps = torch.randn((Ncoils,N,N),dtype=torch.complex64)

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

        results = {'cpu': [], 'cuda': []}
        results_tkbn = {'cpu': [], 'cuda': []}
        results_sp = {'cpu': [], 'cuda': []}

        for device in devices:
            torch_device = torch.device(device)
            coord = coord.to(torch_device)
            image = image.to(torch_device)
            smaps = smaps.to(torch_device)
            dcf = dcf.to(torch_device)

            # YANUFFT Results
            start_event.record()
            kdata = yanufft.ops.SENSE.apply(coord, image, smaps, coil_batch_size)
            end_event.record()
            torch.cuda.synchronize()  # Ensure all operations are complete before measuring time
            time_yanufft_SENSE = start_event.elapsed_time(end_event)  # Time in milliseconds

            start_event.record()
            out_image = yanufft.ops.SENSEadjoint.apply(coord, kdata * dcf, smaps, coil_batch_size)
            end_event.record()
            torch.cuda.synchronize()  # Ensure all operations are complete before measuring time
            time_yanufft_SENSE_adjoint = start_event.elapsed_time(end_event)  # Time in milliseconds

            import sigpy as sp
            import sigpy.mri as mri
            import cupy as cp
            image_sp = sp.from_pytorch(image)
            smaps_sp = sp.from_pytorch(smaps)
            coord_sp = sp.from_pytorch(coord)
            dcf_sp = sp.from_pytorch(dcf)

            sense_op = mri.linop.Sense(smaps_sp, coord=coord_sp, weights=dcf_sp, coil_batch_size=coil_batch_size)
            sense_adjoint = sense_op.H

            start_event.record()
            kdata_sigpy = sense_op.apply(image_sp)
            end_event.record()
            torch.cuda.synchronize()  # Ensure all operations are complete before measuring time
            time_sigpy_SENSE = start_event.elapsed_time(end_event)  # Time in milliseconds

            start_event.record()
            out_image_sigpy = sense_adjoint.apply(kdata_sigpy)
            end_event.record()
            torch.cuda.synchronize()  # Ensure all operations are complete before measuring time
            time_sigpy_SENSE_adjoint = start_event.elapsed_time(end_event)  # Time in milliseconds

            # Get the error
            kdata_sigpy = torch.tensor(sp.to_device(kdata_sigpy, sp.Device(sp.cpu_device))).to(device)
            out_image_sigpy = torch.tensor(sp.to_device(out_image_sigpy, sp.Device(sp.cpu_device))).to(device)

            print(f'--- {ndim}D --- Batch Size {coil_batch_size}')
            print(f"Device: {device}")
            print(f'\tYANUFFT SENSE                      {torch.mean(torch.abs(kdata))} {torch.max(torch.abs(kdata))}')
            print(f'\tSigPy SENSE                        {torch.mean(torch.abs(kdata_sigpy))} {torch.max(torch.abs(kdata_sigpy))}')
            print(f'\tYANUFFT SENSE Time:                {time_yanufft_SENSE} ms')
            print(f'\tSigPy SENSE Time:                  {time_sigpy_SENSE} ms')
            print('\n')
            print(f'\tYANUFFT SENSE Adjoint              {torch.mean(torch.abs(out_image))} {torch.max(torch.abs(out_image))}')
            print(f'\tSigPy SENSE Adjoint                {torch.mean(torch.abs(out_image_sigpy))} {torch.max(torch.abs(out_image_sigpy))}')
            print(f'\tYANUFFT SENSE Adjoint Time:        {time_yanufft_SENSE_adjoint} ms')
            print(f'\tSigPy SENSE Adjoint Time:          {time_sigpy_SENSE_adjoint} ms')

            print('Ratios:')
            print(f'\tYANUFFT/SigPy SENSE:               {torch.mean(torch.abs(kdata)) / torch.mean(torch.abs(kdata_sigpy))}')
            print(f'\tYANUFFT/SigPy SENSE Adjoint:       {torch.mean(torch.abs(out_image)) / torch.mean(torch.abs(out_image_sigpy))}')

            print('Errors:')
            print(f'\tYANUFFT/SigPy SENSE Error:         {torch.mean(torch.abs(kdata - kdata_sigpy))/ torch.mean(torch.abs(kdata_sigpy))}')
            print(f'\tYANUFFT/SigPy SENSE Adjoint Error: {torch.mean(torch.abs(out_image - out_image_sigpy))/ torch.mean(torch.abs(out_image_sigpy))}')
            print('---------------\n\n')

