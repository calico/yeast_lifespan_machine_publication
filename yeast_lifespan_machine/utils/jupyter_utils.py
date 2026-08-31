import matplotlib.pyplot as plt
from matplotlib import animation, rc

def display_animation(
    stack,
    interval=125,
    html_method='to_html5_video',
    subplot_kwargs=None,
    ):
    '''
    Display animation in a jupyter notebook.

    html methods: 'to_html5_video' | 'to_jshtml'
    '''
    from IPython.display import HTML
    anim = create_animation_with_frame_index(stack, interval=interval, subplot_kwargs=subplot_kwargs)
    if not hasattr(anim, html_method):
        raise AttributeError(f'Animation does not have a method `{html_method}`')
    return HTML(getattr(anim, html_method)())

def create_animation_with_frame_index(stack, interval=125, subplot_kwargs=None):
    '''
    Create an animation of the stack.

    Adds a timestamp of the gram index.

    Returned object can be saved as a gif by:

    anim = create_animation(stack)
    anim.save('stack.gif', writer='pillow')
    '''
    if subplot_kwargs is None:
        subplot_kwargs = {}
    if 'figsize' not in subplot_kwargs:
        subplot_kwargs.update(figsize=(3*stack.shape[-1]//stack.shape[-2], 3))
    print(subplot_kwargs)
    fig, ax = plt.subplots(**subplot_kwargs)
    img = ax.imshow(stack[0, :, :], cmap='gray')
    ax.tick_params(
        axis="both",
        left=False,
        right=False,
        labelleft=False,
        labelright=False,
        top=False,
        bottom=False,
        labeltop=False,
        labelbottom=False,
    )

    time_text = ax.text(
        10, stack.shape[-2]-30, f't-{0:3d}', fontsize=15, color='w')

    def animate(t):
        img.set_data(stack[t, :, :])
        time_text.set_text(f't:{t}')
        return (img,)

    def init():
        img.set_data(stack[0, :, :])
        return (img,)

    anim = animation.FuncAnimation(
        fig,
        animate,
        init_func=init,
        frames=stack.shape[0],
        interval=interval,
        blit=True
    )
    return anim
