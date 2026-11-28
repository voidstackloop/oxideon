//! Python bindings for `oxideon_engines::crypto::secure` (the public API is `oxideon.crypto`).

#[cfg(any(feature = "secure-crypto", feature = "fhe"))]
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
#[cfg(any(feature = "secure-crypto", feature = "fhe"))]
use pyo3::types::PyBytes;

#[cfg(any(feature = "secure-crypto", feature = "fhe"))]
fn err(e: oxideon_core::error::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[cfg(feature = "secure-crypto")]
mod secure {
    use super::*;
    use oxideon_engines::crypto::secure::{kem, sharing, zk};

    fn arr32(what: &str, b: &[u8]) -> PyResult<[u8; 32]> {
        b.try_into().map_err(|_| PyValueError::new_err(format!("{what} must be 32 bytes, got {}", b.len())))
    }

    #[pyfunction]
    #[pyo3(name = "_mlkem_keygen")]
    fn mlkem_keygen<'py>(py: Python<'py>, level: usize) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let level = kem::MlKemLevel::from_bits(level).map_err(err)?;
        let (pk, sk) = py.detach(|| kem::keygen(level));
        Ok((PyBytes::new(py, &pk), PyBytes::new(py, &sk)))
    }

    #[pyfunction]
    #[pyo3(name = "_mlkem_encapsulate")]
    fn mlkem_encapsulate<'py>(py: Python<'py>, public_key: &[u8], level: usize) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let level = kem::MlKemLevel::from_bits(level).map_err(err)?;
        let (ct, ss) = py.detach(|| kem::encapsulate(level, public_key)).map_err(err)?;
        Ok((PyBytes::new(py, &ct), PyBytes::new(py, &ss[..])))
    }

    #[pyfunction]
    #[pyo3(name = "_mlkem_decapsulate")]
    fn mlkem_decapsulate<'py>(py: Python<'py>, secret_key: &[u8], ciphertext: &[u8], level: usize) -> PyResult<Bound<'py, PyBytes>> {
        let level = kem::MlKemLevel::from_bits(level).map_err(err)?;
        let ss = py.detach(|| kem::decapsulate(level, secret_key, ciphertext)).map_err(err)?;
        Ok(PyBytes::new(py, &ss[..]))
    }

    #[pyfunction]
    #[pyo3(name = "_feldman_split")]
    fn feldman_split<'py>(py: Python<'py>, secret: &[u8], threshold: usize, n: usize) -> PyResult<(Vec<Bound<'py, PyBytes>>, Bound<'py, PyBytes>)> {
        let (shares, comm) = py.detach(|| sharing::split(secret, threshold, n)).map_err(err)?;
        Ok((shares.iter().map(|s| PyBytes::new(py, &s.to_bytes())).collect(), PyBytes::new(py, &comm.to_bytes())))
    }

    #[pyfunction]
    #[pyo3(name = "_feldman_verify")]
    fn feldman_verify(share: &[u8], commitments: &[u8]) -> PyResult<bool> {
        let c = sharing::FeldmanCommitments::from_bytes(commitments).map_err(err)?;
        let s = sharing::FeldmanShare::from_bytes(share).map_err(err)?;
        Ok(c.verify(&s).is_ok())
    }

    #[pyfunction]
    #[pyo3(name = "_feldman_combine")]
    #[pyo3(signature = (shares, commitments=None))]
    fn feldman_combine<'py>(py: Python<'py>, shares: Vec<Vec<u8>>, commitments: Option<&[u8]>) -> PyResult<Bound<'py, PyBytes>> {
        let shares = shares.iter().map(|b| sharing::FeldmanShare::from_bytes(b)).collect::<Result<Vec<_>, _>>().map_err(err)?;
        let c = commitments.map(sharing::FeldmanCommitments::from_bytes).transpose().map_err(err)?;
        let secret = py.detach(|| sharing::combine(&shares, c.as_ref())).map_err(err)?;
        Ok(PyBytes::new(py, &secret))
    }

    /// A quantized MLP for zero-knowledge inference proofs (see `oxideon.crypto`).
    #[pyclass(name = "_QuantizedMlp", module = "oxideon", frozen)]
    pub struct PyQuantizedMlp(zk::QuantizedMlp);

    #[pymethods]
    impl PyQuantizedMlp {
        #[new]
        fn new(dims: Vec<usize>, shift: u32, weights: Vec<Vec<i16>>, biases: Vec<Vec<i32>>) -> PyResult<Self> {
            let shape = zk::MlpShape::new(dims, shift).map_err(err)?;
            zk::QuantizedMlp::new(shape, weights, biases).map(Self).map_err(err)
        }

        fn forward(&self, x: Vec<i32>) -> PyResult<Vec<i32>> {
            self.0.forward(&x).map_err(err)
        }

        fn commitment<'py>(&self, py: Python<'py>, salt: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
            Ok(PyBytes::new(py, &self.0.commitment(&arr32("salt", salt)?)))
        }

        fn commit<'py>(&self, py: Python<'py>) -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
            let (c, s) = self.0.commit();
            (PyBytes::new(py, &c), PyBytes::new(py, &s))
        }

        #[getter]
        fn dims(&self) -> Vec<usize> {
            self.0.shape.dims.clone()
        }

        #[getter]
        fn shift(&self) -> u32 {
            self.0.shape.shift
        }
    }

    /// Groth16 proving key for one model shape.
    #[pyclass(name = "_ZkProvingKey", module = "oxideon", frozen)]
    pub struct PyZkProvingKey(zk::ProvingKey);

    /// Groth16 verifying key for one model shape.
    #[pyclass(name = "_ZkVerifyingKey", module = "oxideon", frozen)]
    pub struct PyZkVerifyingKey(zk::VerifyingKey);

    #[pymethods]
    impl PyZkProvingKey {
        fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
            Ok(PyBytes::new(py, &self.0.to_bytes().map_err(err)?))
        }

        #[staticmethod]
        fn from_bytes(py: Python<'_>, b: &[u8]) -> PyResult<Self> {
            py.detach(|| zk::ProvingKey::from_bytes(b)).map(Self).map_err(err)
        }

        fn verifying_key(&self) -> PyZkVerifyingKey {
            PyZkVerifyingKey(self.0.verifying_key())
        }

        fn prove<'py>(&self, py: Python<'py>, model: &PyQuantizedMlp, salt: &[u8], x: Vec<i32>) -> PyResult<(Vec<i32>, Bound<'py, PyBytes>)> {
            let salt = arr32("salt", salt)?;
            let (y, proof) = py.detach(|| zk::prove(&self.0, &model.0, &salt, &x)).map_err(err)?;
            Ok((y, PyBytes::new(py, &proof)))
        }
    }

    #[pymethods]
    impl PyZkVerifyingKey {
        fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
            Ok(PyBytes::new(py, &self.0.to_bytes().map_err(err)?))
        }

        #[staticmethod]
        fn from_bytes(b: &[u8]) -> PyResult<Self> {
            zk::VerifyingKey::from_bytes(b).map(Self).map_err(err)
        }

        fn verify(&self, py: Python<'_>, commitment: &[u8], x: Vec<i32>, y: Vec<i32>, proof: &[u8]) -> PyResult<bool> {
            let c = arr32("commitment", commitment)?;
            py.detach(|| self.0.verify(&c, &x, &y, proof)).map_err(err)
        }
    }

    #[pyfunction]
    #[pyo3(name = "_zk_setup")]
    fn zk_setup(py: Python<'_>, dims: Vec<usize>, shift: u32) -> PyResult<(PyZkProvingKey, PyZkVerifyingKey)> {
        let shape = zk::MlpShape::new(dims, shift).map_err(err)?;
        let (pk, vk) = py.detach(|| zk::setup(&shape)).map_err(err)?;
        Ok((PyZkProvingKey(pk), PyZkVerifyingKey(vk)))
    }

    pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(mlkem_keygen, m)?)?;
        m.add_function(wrap_pyfunction!(mlkem_encapsulate, m)?)?;
        m.add_function(wrap_pyfunction!(mlkem_decapsulate, m)?)?;
        m.add_function(wrap_pyfunction!(feldman_split, m)?)?;
        m.add_function(wrap_pyfunction!(feldman_verify, m)?)?;
        m.add_function(wrap_pyfunction!(feldman_combine, m)?)?;
        m.add_function(wrap_pyfunction!(zk_setup, m)?)?;
        m.add_class::<PyQuantizedMlp>()?;
        m.add_class::<PyZkProvingKey>()?;
        m.add_class::<PyZkVerifyingKey>()?;
        Ok(())
    }
}

#[cfg(feature = "fhe")]
mod fhe {
    use super::*;
    use oxideon_engines::crypto::secure::fhe;

    /// TFHE secret key (encrypt / decrypt).
    #[pyclass(name = "_FheClientKey", module = "oxideon", frozen)]
    pub struct PyFheClientKey(fhe::FheClientKey);

    /// TFHE evaluation key (compute on ciphertexts).
    #[pyclass(name = "_FheServerKey", module = "oxideon", frozen)]
    pub struct PyFheServerKey(fhe::FheServerKey);

    #[pymethods]
    impl PyFheClientKey {
        fn encrypt<'py>(&self, py: Python<'py>, values: Vec<i64>) -> PyResult<Bound<'py, PyBytes>> {
            let ct = py.detach(|| self.0.encrypt(&values)).map_err(err)?;
            Ok(PyBytes::new(py, &ct))
        }

        fn decrypt(&self, py: Python<'_>, ciphertexts: &[u8]) -> PyResult<Vec<i64>> {
            py.detach(|| self.0.decrypt(ciphertexts)).map_err(err)
        }

        fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
            Ok(PyBytes::new(py, &self.0.to_bytes().map_err(err)?))
        }

        #[staticmethod]
        fn from_bytes(b: &[u8]) -> PyResult<Self> {
            fhe::FheClientKey::from_bytes(b).map(Self).map_err(err)
        }
    }

    #[pymethods]
    impl PyFheServerKey {
        fn linear<'py>(&self, py: Python<'py>, x: &[u8], weights: Vec<i64>, bias: Vec<i64>, out_dim: usize) -> PyResult<Bound<'py, PyBytes>> {
            let y = py.detach(|| self.0.linear(x, &weights, &bias, out_dim)).map_err(err)?;
            Ok(PyBytes::new(py, &y))
        }

        fn relu<'py>(&self, py: Python<'py>, x: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
            let y = py.detach(|| self.0.relu(x)).map_err(err)?;
            Ok(PyBytes::new(py, &y))
        }

        fn add<'py>(&self, py: Python<'py>, x: &[u8], y: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
            let z = py.detach(|| self.0.add(x, y)).map_err(err)?;
            Ok(PyBytes::new(py, &z))
        }

        fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
            Ok(PyBytes::new(py, &self.0.to_bytes().map_err(err)?))
        }

        #[staticmethod]
        fn from_bytes(py: Python<'_>, b: &[u8]) -> PyResult<Self> {
            py.detach(|| fhe::FheServerKey::from_bytes(b)).map(Self).map_err(err)
        }
    }

    #[pyfunction]
    #[pyo3(name = "_fhe_keygen")]
    fn fhe_keygen(py: Python<'_>) -> (PyFheClientKey, PyFheServerKey) {
        let (c, s) = py.detach(fhe::keygen);
        (PyFheClientKey(c), PyFheServerKey(s))
    }

    pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(fhe_keygen, m)?)?;
        m.add_class::<PyFheClientKey>()?;
        m.add_class::<PyFheServerKey>()?;
        Ok(())
    }
}

/// Registers whichever crypto backends this build was compiled with.
pub fn register_crypto(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "secure-crypto")]
    secure::register(m)?;
    #[cfg(feature = "fhe")]
    fhe::register(m)?;
    let _ = m;
    Ok(())
}
