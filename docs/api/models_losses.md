# Models & Losses

## Stage 1 Encoders
```{eval-rst}
.. autoclass:: dynast.models.encoder.FeedForwardEncoder
   :members:
   :show-inheritance:

.. autoclass:: dynast.models.encoder.SpatialEncoder
   :members:
   :show-inheritance:

.. autoclass:: dynast.models.encoder.MLP
   :members:
   :show-inheritance:

.. autoclass:: dynast.models.encoder.AttentivePooling
   :members:
   :show-inheritance:

.. autofunction:: dynast.models.encoder.gather_neighbour
```

## Stage 1 Decoders
```{eval-rst}
.. automodule:: dynast.models.decoder
   :members:
```

## Stage 2 Latent Transcriptional ODE
```{eval-rst}
.. automodule:: dynast.models.dynamics
   :members:
```

## Stage 2 Coordinate-Flow ODE
```{eval-rst}
.. automodule:: dynast.models.flow
   :members:
```

## Optimal Transport & Spatial Losses
```{eval-rst}
.. automodule:: dynast.losses.distribution
   :members:
```

```{eval-rst}
.. automodule:: dynast.losses.spatial
   :members:
```
