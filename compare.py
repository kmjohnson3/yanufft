import torch
import yanufft
import data_sim

if __name__ == "__main__":

    # Test the nufft and nufft_adjoint functions with fake data
    print("Testing NUFFT and NUFFT Adjoint...")

    # Fake data
    N = 256
    Ncoils = 4
    coil_batch_size = None
    

    # Benchmarking for rough comparisons
    if torch.cuda.is_available():
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
    else:
        start_event = None
        end_event = None

    for ndim in [3,2]:
        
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
            kdata = yanufft.ops.SENSE.apply(coord, image, smaps, coil_batch_size)* torch.sqrt(dcf)
            end_event.record()
            torch.cuda.synchronize()  # Ensure all operations are complete before measuring time
            time_yanufft_SENSE = start_event.elapsed_time(end_event)  # Time in milliseconds

            start_event.record()
            out_image = yanufft.ops.SENSEadjoint.apply(coord, kdata * torch.sqrt(dcf), smaps, coil_batch_size)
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


            plots_on = True
            if plots_on:
                import matplotlib.pyplot as plt
                import numpy as np
                plt.figure(figsize=(12, 6))

                if ndim == 3:
                    im_yanufft = out_image.cpu().numpy()[N//2]
                    im_sigpy = out_image_sigpy.cpu().numpy()[N//2]
                else:
                    im_yanufft = out_image.cpu().numpy()
                    im_sigpy = out_image_sigpy.cpu().numpy()
                
                plt.subplot(2, 2, 1)
                plt.imshow(np.abs(im_yanufft), cmap='gray')
                plt.title('YANUFFT SENSE Adjoint')
                
                plt.subplot(2, 2, 2)
                plt.imshow(np.abs(im_sigpy), cmap='gray')
                plt.title('SigPy SENSE Adjoint')
                

                plt.subplot(2, 2, 3)
                plt.imshow(np.abs(im_yanufft - im_sigpy), cmap='gray')
                plt.title('Difference')

                plt.subplot(2, 2, 4)
                plt.imshow(np.abs(im_yanufft)/np.abs(im_sigpy), cmap='gray')
                plt.title('Ratio')
                plt.clim(0, 2)  # Set color limits for better visualization
                plt.suptitle(f'{ndim}D {device}')

                # Non-blocking so the comparison keeps running
                plt.show(block=False)
                plt.pause(0.1)  

    # Keep all figures open at the end (no-op on non-interactive backends)
    import matplotlib.pyplot as plt
    if plt.get_fignums():
        plt.show()
