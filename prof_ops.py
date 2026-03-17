import os
import data_sim
import torch
import yanufft
import data_sim

if __name__ == "__main__":

    # Test the nufft and nufft_adjoint functions with fake data
    print("Profiling NUFFT and NUFFT Adjoint...")

    # Fake data
    N = 256
    Ncoils = 8
    coil_batch_size = None


    for ndim in [2,3]:

        if ndim == 3:
            image, smaps, coord, dcf, kdata, Ntensor = data_sim.get_data3D(N, Ncoils, n_points=N**2//20)
        elif ndim == 2:
            image, smaps, coord, dcf, kdata, Ntensor = data_sim.get_data2D(N, Ncoils, n_points=N)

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
