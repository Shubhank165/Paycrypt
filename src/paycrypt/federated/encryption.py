"""
Encryption Providers for Federated Learning.

Implements secure aggregation protocols and optional homomorphic encryption
for enhanced privacy during model aggregation.
"""
from __future__ import annotations
import hashlib
import secrets
from typing import Any

import numpy as np
from numpy.typing import NDArray
import torch
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend

from paycrypt.core.interfaces import IEncryptionProvider
from paycrypt.core.logging import get_logger

logger = get_logger(__name__)


class SecureAggregationProtocol:
    """
    Implements the Secure Aggregation protocol.

    Based on "Practical Secure Aggregation for Privacy-Preserving
    Machine Learning" (Bonawitz et al., 2017).
    """

    def __init__(
        self,
        client_id: str,
        num_clients: int,
        threshold: int | None = None,
    ) -> None:
        """
        Initialize secure aggregation protocol.

        Args:
            client_id: Unique identifier for this client.
            num_clients: Total number of participating clients.
            threshold: Minimum clients for recovery (default: 2/3).
        """
        self.client_id = client_id
        self.num_clients = num_clients
        self.threshold = threshold or (2 * num_clients // 3)

        # Generate key pairs
        self._private_key = rsa.generate_private_key(
            public_exponent=65537,
            key_size=2048,
            backend=default_backend(),
        )
        self._public_key = self._private_key.public_key()

        # Pairwise masks (to be established with other clients)
        self._pairwise_seeds: dict[str, bytes] = {}
        self._pairwise_masks: dict[str, NDArray[Any]] = {}

        logger.info(
            "secure_aggregation_initialized",
            client_id=client_id,
            num_clients=num_clients,
        )

    def get_public_key_bytes(self) -> bytes:
        """Get public key for key exchange."""
        return self._public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )

    def establish_pairwise_seed(
        self,
        other_client_id: str,
        other_public_key_bytes: bytes,
    ) -> bytes:
        """
        Establish shared seed with another client using Diffie-Hellman.

        For simplicity, we use RSA key exchange here.
        In production, use proper ECDH.

        Args:
            other_client_id: ID of the other client.
            other_public_key_bytes: Other client's public key.

        Returns:
            Encrypted shared seed to send to the other client.
        """
        # Generate random seed
        seed = secrets.token_bytes(32)

        # Store seed locally
        self._pairwise_seeds[other_client_id] = seed

        # Encrypt seed with other client's public key
        other_public_key = serialization.load_pem_public_key(
            other_public_key_bytes,
            backend=default_backend(),
        )

        encrypted_seed = other_public_key.encrypt(
            seed,
            padding.OAEP(
                mgf=padding.MGF1(algorithm=hashes.SHA256()),
                algorithm=hashes.SHA256(),
                label=None,
            ),
        )

        return encrypted_seed

    def receive_pairwise_seed(
        self,
        other_client_id: str,
        encrypted_seed: bytes,
    ) -> None:
        """
        Receive and store shared seed from another client.

        Args:
            other_client_id: ID of the other client.
            encrypted_seed: Encrypted seed from the other client.
        """
        seed = self._private_key.decrypt(
            encrypted_seed,
            padding.OAEP(
                mgf=padding.MGF1(algorithm=hashes.SHA256()),
                algorithm=hashes.SHA256(),
                label=None,
            ),
        )
        self._pairwise_seeds[other_client_id] = seed

    def _generate_mask(
        self,
        seed: bytes,
        shape: tuple[int, ...],
        round_num: int,
    ) -> NDArray[Any]:
        """Generate deterministic mask from seed."""
        # Create deterministic seed for this round
        round_seed = hashlib.sha256(
            seed + round_num.to_bytes(4, 'big')
        ).digest()

        # Use seed to generate random mask
        rng = np.random.Generator(np.random.PCG64(
            int.from_bytes(round_seed[:8], 'big')
        ))

        return rng.standard_normal(shape).astype(np.float32)

    def mask_weights(
        self,
        weights: list[NDArray[Any]],
        round_num: int,
    ) -> list[NDArray[Any]]:
        """
        Apply pairwise masks to weights.

        For each pair (i, j) where i < j:
        - Client i adds mask
        - Client j subtracts mask
        Masks cancel when aggregated.

        Args:
            weights: Model weights to mask.
            round_num: Current round number.

        Returns:
            Masked weights.
        """
        masked = [w.copy() for w in weights]

        for other_id, seed in self._pairwise_seeds.items():
            for layer_idx, layer_weights in enumerate(masked):
                mask = self._generate_mask(seed, layer_weights.shape, round_num)

                # Determine if we add or subtract based on client ID ordering
                if self.client_id < other_id:
                    masked[layer_idx] = masked[layer_idx] + mask
                else:
                    masked[layer_idx] = masked[layer_idx] - mask

        return masked

    def add_self_mask(
        self,
        weights: list[NDArray[Any]],
        round_num: int,
    ) -> tuple[list[NDArray[Any]], bytes]:
        """
        Add self-mask for dropout resilience.

        If a client drops out, their self-mask shares can be
        reconstructed by surviving clients.

        Args:
            weights: Model weights to mask.
            round_num: Current round number.

        Returns:
            Tuple of (masked weights, mask seed for secret sharing).
        """
        # Generate random seed for self-mask
        self_seed = secrets.token_bytes(32)

        masked = []
        for layer_weights in weights:
            mask = self._generate_mask(self_seed, layer_weights.shape, round_num)
            masked.append(layer_weights + mask)

        return masked, self_seed


class HomomorphicEncryption(IEncryptionProvider):
    """
    Homomorphic Encryption provider using Paillier scheme.

    Allows computation on encrypted data without decryption.
    Note: For production, use a proper HE library like TenSEAL.
    """

    def __init__(
        self,
        key_size: int = 2048,
        precision: int = 32,
    ) -> None:
        """
        Initialize homomorphic encryption.

        Args:
            key_size: RSA key size for Paillier.
            precision: Precision for fixed-point encoding.
        """
        self.key_size = key_size
        self.precision = precision
        self._public_key: Any = None
        self._private_key: Any = None
        self._is_initialized = False

        # Try to import phe library
        try:
            import phe
            self._phe = phe
            self._init_keys()
        except ImportError:
            logger.warning(
                "phe library not installed, HE will use mock implementation"
            )
            self._phe = None

    def _init_keys(self) -> None:
        """Initialize Paillier key pair."""
        if self._phe:
            self._public_key, self._private_key = self._phe.paillier.generate_paillier_keypair(
                n_length=self.key_size
            )
            self._is_initialized = True
            logger.info("homomorphic_encryption_initialized", key_size=self.key_size)

    def _tensor_to_list(self, tensor: torch.Tensor) -> list[float]:
        """Flatten tensor to list of floats."""
        return tensor.detach().cpu().numpy().flatten().tolist()

    def _list_to_tensor(
        self,
        values: list[float],
        shape: tuple[int, ...],
    ) -> torch.Tensor:
        """Reshape list back to tensor."""
        return torch.tensor(values).reshape(shape)

    def encrypt_model_update(
        self,
        gradients: dict[str, torch.Tensor],
    ) -> bytes:
        """
        Encrypt model gradients using homomorphic encryption.

        Args:
            gradients: Model gradients as tensors.

        Returns:
            Serialized encrypted gradients.
        """
        import pickle

        if not self._is_initialized:
            # Mock implementation - just serialize
            logger.warning("using_mock_encryption")
            return pickle.dumps(gradients)

        encrypted_gradients: dict[str, Any] = {}

        for name, tensor in gradients.items():
            values = self._tensor_to_list(tensor)
            encrypted_values = [
                self._public_key.encrypt(v) for v in values
            ]
            encrypted_gradients[name] = {
                "encrypted": encrypted_values,
                "shape": tensor.shape,
            }

        return pickle.dumps(encrypted_gradients)

    def decrypt_model_update(
        self,
        encrypted: bytes,
    ) -> dict[str, torch.Tensor]:
        """
        Decrypt model gradients.

        Args:
            encrypted: Serialized encrypted gradients.

        Returns:
            Decrypted gradients as tensors.
        """
        import pickle

        encrypted_gradients = pickle.loads(encrypted)

        if not self._is_initialized:
            # Mock implementation
            return encrypted_gradients

        decrypted: dict[str, torch.Tensor] = {}

        for name, data in encrypted_gradients.items():
            decrypted_values = [
                self._private_key.decrypt(v) for v in data["encrypted"]
            ]
            decrypted[name] = self._list_to_tensor(
                decrypted_values, data["shape"]
            )

        return decrypted

    def aggregate_encrypted(
        self,
        encrypted_updates: list[bytes],
    ) -> bytes:
        """
        Aggregate encrypted updates homomorphically.

        Args:
            encrypted_updates: List of encrypted gradient updates.

        Returns:
            Aggregated encrypted update.
        """
        import pickle

        if not encrypted_updates:
            raise ValueError("No updates to aggregate")

        if not self._is_initialized:
            # Mock: Just average
            all_gradients = [pickle.loads(e) for e in encrypted_updates]
            aggregated = {}
            for name in all_gradients[0].keys():
                stacked = torch.stack([g[name] for g in all_gradients])
                aggregated[name] = stacked.mean(dim=0)
            return pickle.dumps(aggregated)

        # Homomorphic aggregation
        all_encrypted = [pickle.loads(e) for e in encrypted_updates]
        aggregated: dict[str, Any] = {}

        for name in all_encrypted[0].keys():
            shape = all_encrypted[0][name]["shape"]
            num_values = len(all_encrypted[0][name]["encrypted"])

            # Sum encrypted values (homomorphic addition)
            summed = []
            for i in range(num_values):
                total = all_encrypted[0][name]["encrypted"][i]
                for other in all_encrypted[1:]:
                    total = total + other[name]["encrypted"][i]
                summed.append(total)

            aggregated[name] = {
                "encrypted": summed,
                "shape": shape,
                "count": len(encrypted_updates),
            }

        return pickle.dumps(aggregated)

    def get_public_key_bytes(self) -> bytes:
        """Serialize public key for distribution."""
        import pickle

        if not self._is_initialized:
            return b""

        return pickle.dumps(self._public_key)


class AESEncryption:
    """
    AES encryption for secure communication.

    Used for encrypting model updates during transit.
    """

    def __init__(self, key: bytes | None = None) -> None:
        """
        Initialize AES encryption.

        Args:
            key: 32-byte AES key. Generated if not provided.
        """
        self.key = key or secrets.token_bytes(32)

    def encrypt(self, data: bytes) -> bytes:
        """
        Encrypt data using AES-GCM.

        Args:
            data: Data to encrypt.

        Returns:
            Encrypted data with nonce prepended.
        """
        nonce = secrets.token_bytes(12)
        cipher = Cipher(
            algorithms.AES(self.key),
            modes.GCM(nonce),
            backend=default_backend(),
        )
        encryptor = cipher.encryptor()
        ciphertext = encryptor.update(data) + encryptor.finalize()

        # Prepend nonce and tag
        return nonce + encryptor.tag + ciphertext

    def decrypt(self, encrypted: bytes) -> bytes:
        """
        Decrypt AES-GCM encrypted data.

        Args:
            encrypted: Encrypted data with nonce prepended.

        Returns:
            Decrypted data.
        """
        nonce = encrypted[:12]
        tag = encrypted[12:28]
        ciphertext = encrypted[28:]

        cipher = Cipher(
            algorithms.AES(self.key),
            modes.GCM(nonce, tag),
            backend=default_backend(),
        )
        decryptor = cipher.decryptor()
        return decryptor.update(ciphertext) + decryptor.finalize()
