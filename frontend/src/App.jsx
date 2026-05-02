import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import Layout from './components/Layout.jsx'
import Home from './pages/Home.jsx'
import Training from './pages/Training.jsx'
import Inference from './pages/Inference.jsx'
import CaseBrowser from './pages/CaseBrowser.jsx'
import Checkpoints from './pages/Checkpoints.jsx'

export default function App() {
  return (
    <BrowserRouter>
      <Layout>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/training" element={<Training />} />
          <Route path="/inference" element={<Inference />} />
          <Route path="/cases" element={<CaseBrowser />} />
          <Route path="/checkpoints" element={<Checkpoints />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  )
}
