"""
Tests for compliance services.
"""

import pytest
from datetime import datetime

from src.compliance.pii import PIIMasker, PIIType
from src.compliance.pci import PCIDSSValidator, ValidationSeverity


class TestPIIMasker:
    """Tests for PII masking."""
    
    def test_detect_email(self):
        """Test email detection."""
        masker = PIIMasker()
        
        text = "Contact me at john.doe@example.com for details"
        detections = masker.detect_pii(text)
        
        assert len(detections) >= 1
        assert any(d.pii_type == PIIType.EMAIL for d in detections)
    
    def test_detect_credit_card(self):
        """Test credit card detection."""
        masker = PIIMasker()
        
        text = "Card number is 4111-1111-1111-1111"
        detections = masker.detect_pii(text)
        
        assert len(detections) >= 1
        assert any(d.pii_type == PIIType.CREDIT_CARD for d in detections)
    
    def test_detect_ssn(self):
        """Test SSN detection."""
        masker = PIIMasker()
        
        text = "SSN: 123-45-6789"
        detections = masker.detect_pii(text)
        
        assert len(detections) >= 1
        assert any(d.pii_type == PIIType.SSN for d in detections)
    
    def test_mask_text(self):
        """Test text masking."""
        masker = PIIMasker()
        
        text = "Email: test@example.com, Card: 4111-1111-1111-1111"
        masked = masker.mask_text(text)
        
        assert "test@example.com" not in masked
        assert "4111-1111-1111-1111" not in masked
    
    def test_mask_dict(self):
        """Test dictionary masking."""
        masker = PIIMasker()
        
        data = {
            "email": "user@example.com",
            "nested": {
                "phone": "555-123-4567",
            },
        }
        
        masked = masker.mask_dict(data)
        
        # Should mask sensitive field content
        assert masked["email"] != "user@example.com" or "*" in masked["email"]
    
    def test_hash_pii(self):
        """Test PII hashing."""
        masker = PIIMasker(salt="test-salt")
        
        hash1 = masker.hash_pii("test@example.com")
        hash2 = masker.hash_pii("test@example.com")
        hash3 = masker.hash_pii("other@example.com")
        
        # Same input should produce same hash
        assert hash1 == hash2
        
        # Different input should produce different hash
        assert hash1 != hash3
    
    def test_sensitive_field_detection(self):
        """Test sensitive field name detection."""
        masker = PIIMasker()
        
        assert masker.is_sensitive_field("email")
        assert masker.is_sensitive_field("phone_number")
        assert masker.is_sensitive_field("ssn")
        assert not masker.is_sensitive_field("transaction_id")


class TestPCIDSSValidator:
    """Tests for PCI-DSS validation."""
    
    def test_detect_unmasked_pan(self):
        """Test detection of unmasked PAN."""
        validator = PCIDSSValidator()
        
        data = {
            "card_number": "4111111111111111",
        }
        
        result = validator.validate_data(data)
        
        assert not result.is_compliant
        assert result.critical_count > 0
    
    def test_detect_cvv_storage(self):
        """Test detection of CVV storage."""
        validator = PCIDSSValidator()
        
        data = {
            "cvv": "123",
        }
        
        result = validator.validate_data(data)
        
        assert not result.is_compliant
        assert any(
            f.title == "CVV storage detected"
            for f in result.findings
        )
    
    def test_compliant_data(self):
        """Test compliant data passes validation."""
        validator = PCIDSSValidator()
        
        data = {
            "masked_pan": "****1234",
            "transaction_id": "tx123",
        }
        
        result = validator.validate_data(data)
        
        assert result.is_compliant
        assert result.critical_count == 0
    
    def test_mask_pan(self):
        """Test PAN masking."""
        validator = PCIDSSValidator()
        
        masked = validator.mask_pan("4111111111111111")
        
        assert masked.endswith("1111")
        assert "*" in masked
        assert len(masked) == 16
    
    def test_validate_transmission_https(self):
        """Test transmission security validation."""
        validator = PCIDSSValidator()
        
        # HTTPS should pass
        result = validator.validate_transmission_security(
            "https://api.example.com/transactions",
            {"strict-transport-security": "max-age=31536000"},
        )
        assert result.is_compliant
        
        # HTTP should fail
        result = validator.validate_transmission_security(
            "http://api.example.com/transactions",
            {},
        )
        assert not result.is_compliant
    
    def test_generate_compliance_report(self):
        """Test compliance report generation."""
        validator = PCIDSSValidator()
        
        # Create some validation results
        results = [
            validator.validate_data({"card": "****1234"}),
            validator.validate_data({"cvv": "123"}),
            validator.validate_data({"name": "John Doe"}),
        ]
        
        report = validator.generate_compliance_report(results)
        
        assert "summary" in report
        assert "total_validations" in report["summary"]
        assert "compliance_rate" in report["summary"]
        assert "by_requirement" in report
