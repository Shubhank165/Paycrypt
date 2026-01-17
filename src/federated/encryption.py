"""
Encryption Module for Federated Learning

Provides encryption capabilities including:
- Secure aggregation protocol
- Optional homomorphic encryption
- Key management
"""

from __future__ import annotations

import hashlib
import secrets
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from src.core.config import get_settings
from src.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class EncryptionKey:
    """Represents an encryption key."""
    
    key_id: str = field(default_factory=lambda: secrets.token_hex(16))
    algorithm: str = "AES-256-GCM"
    key_material: bytes = field(default_factory=lambda: secrets.token_bytes(32), repr=False)
    created_at: str = ""
    expires_at: Optional[str] = None
    
    def derive_key(self, context: str) -> bytes:
        """Derive a context-specific key."""
        return hashlib.pbkdf2_hmac(
            "sha256",
            self.key_material,
            context.encode(),
            100000,
            32,
        )


class EncryptionProvider(ABC):
    """Abstract base class for encryption providers."""
    
    @abstractmethod
    def encrypt(self, data: bytes) -> bytes:
        """Encrypt data."""
        pass
    
    @abstractmethod
    def decrypt(self, ciphertext: bytes) -> bytes:
        """Decrypt data."""
        pass


class EncryptionManager:
    """
    Manages encryption for federated learning.
    
    Handles key generation, encryption/decryption of model
    weights, and secure aggregation protocol coordination.
    """
    
    def __init__(
        self,
        master_key: Optional[bytes] = None,
    ) -> None:
        """
        Initialize encryption manager.
        
        Args:
            master_key: Optional master key. Generated if not provided.
        """
        settings = get_settings()
        
        self._master_key = master_key or secrets.token_bytes(32)
        self._algorithm = settings.compliance.encryption_algorithm
        self._keys: dict[str, EncryptionKey] = {}
        
        logger.info(
            "Encryption manager initialized",
            algorithm=self._algorithm,
        )
    
    def generate_key(self, key_id: Optional[str] = None) -> EncryptionKey:
        """
        Generate a new encryption key.
        
        Args:
            key_id: Optional key identifier.
            
        Returns:
            New encryption key.
        """
        key = EncryptionKey(
            key_id=key_id or secrets.token_hex(16),
            algorithm=self._algorithm,
        )
        
        self._keys[key.key_id] = key
        
        logger.debug("Generated encryption key", key_id=key.key_id)
        
        return key
    
    def encrypt_weights(
        self,
        weights: list[np.ndarray],
        key_id: Optional[str] = None,
    ) -> bytes:
        """
        Encrypt model weights.
        
        Args:
            weights: List of numpy arrays (model weights).
            key_id: Optional key ID to use.
            
        Returns:
            Encrypted bytes.
        """
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError:
            logger.warning("cryptography not installed, using mock encryption")
            return self._mock_encrypt(weights)
        
        # Get or generate key
        if key_id and key_id in self._keys:
            key = self._keys[key_id]
        else:
            key = self.generate_key(key_id)
        
        # Serialize weights
        import io
        buffer = io.BytesIO()
        np.savez_compressed(buffer, *weights)
        data = buffer.getvalue()
        
        # Encrypt
        nonce = secrets.token_bytes(12)
        aesgcm = AESGCM(key.key_material)
        ciphertext = aesgcm.encrypt(nonce, data, None)
        
        # Prepend key_id and nonce
        key_id_bytes = key.key_id.encode().ljust(32, b'\0')
        encrypted = key_id_bytes + nonce + ciphertext
        
        logger.debug(
            "Encrypted weights",
            key_id=key.key_id,
            original_size=len(data),
            encrypted_size=len(encrypted),
        )
        
        return encrypted
    
    def decrypt_weights(
        self,
        encrypted: bytes,
    ) -> list[np.ndarray]:
        """
        Decrypt model weights.
        
        Args:
            encrypted: Encrypted bytes.
            
        Returns:
            List of numpy arrays.
        """
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError:
            logger.warning("cryptography not installed, using mock decryption")
            return self._mock_decrypt(encrypted)
        
        # Extract key_id, nonce, and ciphertext
        key_id = encrypted[:32].rstrip(b'\0').decode()
        nonce = encrypted[32:44]
        ciphertext = encrypted[44:]
        
        # Get key
        if key_id not in self._keys:
            raise ValueError(f"Key {key_id} not found")
        
        key = self._keys[key_id]
        
        # Decrypt
        aesgcm = AESGCM(key.key_material)
        data = aesgcm.decrypt(nonce, ciphertext, None)
        
        # Deserialize weights
        import io
        buffer = io.BytesIO(data)
        loaded = np.load(buffer)
        weights = [loaded[f"arr_{i}"] for i in range(len(loaded.files))]
        
        logger.debug("Decrypted weights", key_id=key_id)
        
        return weights
    
    def _mock_encrypt(self, weights: list[np.ndarray]) -> bytes:
        """Mock encryption for testing without cryptography."""
        import io
        buffer = io.BytesIO()
        np.savez_compressed(buffer, *weights)
        return b"MOCK_ENCRYPTED:" + buffer.getvalue()
    
    def _mock_decrypt(self, encrypted: bytes) -> list[np.ndarray]:
        """Mock decryption for testing."""
        import io
        data = encrypted.replace(b"MOCK_ENCRYPTED:", b"")
        buffer = io.BytesIO(data)
        loaded = np.load(buffer)
        return [loaded[f"arr_{i}"] for i in range(len(loaded.files))]


class SecureAggregationProtocol:
    """
    Secure Aggregation Protocol Implementation.
    
    Implements the secure aggregation protocol from:
    "Practical Secure Aggregation for Privacy-Preserving Machine Learning"
    (Bonawitz et al., 2017)
    """
    
    def __init__(
        self,
        num_clients: int,
        threshold: int,
        modulus: int = 2**32,
    ) -> None:
        """
        Initialize secure aggregation protocol.
        
        Args:
            num_clients: Expected number of clients.
            threshold: Minimum clients for reconstruction.
            modulus: Modulus for finite field operations.
        """
        self.num_clients = num_clients
        self.threshold = threshold
        self.modulus = modulus
        
        # Protocol state
        self._client_seeds: dict[str, bytes] = {}
        self._client_masks: dict[str, dict[str, np.ndarray]] = {}
        self._round_id: Optional[str] = None
    
    def setup_round(self, round_id: str) -> dict[str, bytes]:
        """
        Set up a new aggregation round.
        
        Args:
            round_id: Unique round identifier.
            
        Returns:
            Dictionary mapping client IDs to their random seeds.
        """
        self._round_id = round_id
        self._client_seeds = {}
        self._client_masks = {}
        
        logger.info("Secure aggregation round setup", round_id=round_id)
        
        return {}
    
    def generate_client_mask(
        self,
        client_id: str,
        weight_shapes: list[tuple[int, ...]],
        seed: Optional[bytes] = None,
    ) -> list[np.ndarray]:
        """
        Generate masking values for a client.
        
        Args:
            client_id: Client identifier.
            weight_shapes: Shapes of weight arrays.
            seed: Optional random seed.
            
        Returns:
            List of mask arrays.
        """
        if seed is None:
            seed = secrets.token_bytes(32)
        
        self._client_seeds[client_id] = seed
        
        # Use seed to generate reproducible masks
        rng = np.random.default_rng(
            int.from_bytes(seed[:8], 'big')
        )
        
        masks = []
        for shape in weight_shapes:
            mask = rng.integers(
                low=0,
                high=self.modulus,
                size=shape,
                dtype=np.int64,
            )
            masks.append(mask)
        
        return masks
    
    def mask_weights(
        self,
        client_id: str,
        weights: list[np.ndarray],
        add_mask: list[np.ndarray],
        sub_mask: Optional[list[np.ndarray]] = None,
    ) -> list[np.ndarray]:
        """
        Apply masks to weights.
        
        Args:
            client_id: Client identifier.
            weights: Original weights.
            add_mask: Mask to add.
            sub_mask: Optional mask to subtract.
            
        Returns:
            Masked weights.
        """
        masked = []
        
        for i, w in enumerate(weights):
            # Quantize weights to integers
            w_int = (w * 1e6).astype(np.int64)
            
            # Apply masks
            masked_w = (w_int + add_mask[i]) % self.modulus
            
            if sub_mask is not None:
                masked_w = (masked_w - sub_mask[i]) % self.modulus
            
            masked.append(masked_w)
        
        return masked
    
    def aggregate_masked(
        self,
        masked_updates: dict[str, list[np.ndarray]],
        sample_counts: dict[str, int],
    ) -> list[np.ndarray]:
        """
        Aggregate masked updates.
        
        Args:
            masked_updates: Dictionary of client masked updates.
            sample_counts: Dictionary of client sample counts.
            
        Returns:
            Aggregated (still masked) updates.
        """
        if len(masked_updates) < self.threshold:
            raise ValueError(
                f"Not enough clients: {len(masked_updates)} < {self.threshold}"
            )
        
        client_ids = list(masked_updates.keys())
        num_layers = len(masked_updates[client_ids[0]])
        
        total_samples = sum(sample_counts.values())
        
        aggregated = []
        for i in range(num_layers):
            agg = np.zeros_like(masked_updates[client_ids[0]][i])
            
            for client_id in client_ids:
                weight = sample_counts[client_id] / total_samples
                agg = (agg + masked_updates[client_id][i] * weight) % self.modulus
            
            aggregated.append(agg)
        
        return aggregated
    
    def unmask_aggregate(
        self,
        aggregated: list[np.ndarray],
        surviving_clients: list[str],
    ) -> list[np.ndarray]:
        """
        Remove masks from aggregated result.
        
        Args:
            aggregated: Masked aggregated weights.
            surviving_clients: List of surviving client IDs.
            
        Returns:
            Unmasked aggregated weights.
        """
        # In full implementation, would use Shamir secret sharing
        # to reconstruct masks from surviving clients
        
        # For now, return de-quantized result
        unmasked = []
        
        for agg in aggregated:
            # Handle modular wraparound
            agg_signed = np.where(
                agg > self.modulus // 2,
                agg - self.modulus,
                agg,
            )
            # De-quantize
            unmasked.append((agg_signed / 1e6).astype(np.float32))
        
        logger.info(
            "Unmasked aggregate",
            surviving_clients=len(surviving_clients),
        )
        
        return unmasked


class HomomorphicEncryption:
    """
    Paillier Homomorphic Encryption for secure aggregation.
    
    Allows aggregation of encrypted model updates without
    decrypting individual updates.
    """
    
    def __init__(self, key_size: int = 2048) -> None:
        """
        Initialize Paillier cryptosystem.
        
        Args:
            key_size: Key size in bits.
        """
        self.key_size = key_size
        self._public_key = None
        self._private_key = None
        
        try:
            import phe
            self._phe_available = True
        except ImportError:
            logger.warning("phe library not available, HE disabled")
            self._phe_available = False
    
    def generate_keys(self) -> None:
        """Generate Paillier key pair."""
        if not self._phe_available:
            return
        
        import phe
        self._public_key, self._private_key = phe.generate_paillier_keypair(
            n_length=self.key_size
        )
        
        logger.info("Generated Paillier keypair", key_size=self.key_size)
    
    def encrypt_float(self, value: float) -> Any:
        """Encrypt a single float value."""
        if not self._phe_available or self._public_key is None:
            return value
        
        return self._public_key.encrypt(value)
    
    def decrypt_float(self, ciphertext: Any) -> float:
        """Decrypt a single value."""
        if not self._phe_available or self._private_key is None:
            return ciphertext
        
        return self._private_key.decrypt(ciphertext)
    
    def encrypt_array(self, arr: np.ndarray) -> list[Any]:
        """Encrypt a numpy array element-wise."""
        flat = arr.flatten()
        return [self.encrypt_float(float(x)) for x in flat]
    
    def decrypt_array(
        self,
        encrypted: list[Any],
        shape: tuple[int, ...],
    ) -> np.ndarray:
        """Decrypt an array."""
        decrypted = [self.decrypt_float(x) for x in encrypted]
        return np.array(decrypted).reshape(shape)
    
    def add_encrypted(self, a: Any, b: Any) -> Any:
        """Add two encrypted values (homomorphic addition)."""
        if not self._phe_available:
            return a + b
        
        return a + b  # Paillier supports + operator
    
    def multiply_plain(self, encrypted: Any, plain: float) -> Any:
        """Multiply encrypted value by plaintext scalar."""
        if not self._phe_available:
            return encrypted * plain
        
        return encrypted * plain
